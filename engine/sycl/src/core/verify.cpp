#define DPCT_PROFILING_ENABLED
#include <initializer_list>
#include "b60_layout_state.hpp"
#include "b60_mtp_q8_cache.hpp"
#include "../qwen4_bmg.hpp"
#ifdef STRATA_Q4_LITE
#include "../kernels/qwen4_greedy_head.hpp"
#include "../kernels/qwen4_output_prefetch.hpp"
#ifdef STRATA_Q4S_BMG_AOT
#include "q4s_hybrid_sum.hpp"
#endif
#endif
#include "../qwen4_hc.hpp"
#include "../qwen4_hc_up_q6.hpp"
#ifdef STRATA_Q4_LITE
#include "../kernels/qwen4_gdn_q5.hpp"
#endif
#include "../qwen4_hc_down_q8.hpp"
// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_doorbell.hpp"
#include "strata/core/window_wait.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kqp_b70.hpp"
#include "strata/kprof.hpp"
#include "strata/core/batch_rows.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/core/batch_telemetry.hpp"
#endif
#include "strata/core/verify.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/verify_env.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/workload_trace.hpp"
#if defined(_WIN32)
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/on_device.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/q4s_expert_sycl.hpp"
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
#include "q4s_hc_workspace.hpp"
#endif
#endif
#endif
#include "strata/core/peer_experts.hpp"
#include "strata/core/ep_mem.hpp"
#include "strata/kernels/ep_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/expert_staging.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "router_projection.hpp"
#include "../kernels/qwen4_moe_down.hpp"
#ifdef STRATA_Q4_LITE
#include "../kernels/qwen4_ple_window.hpp"
#include "../kernels/qwen4_qsa_prepare.hpp"
#endif
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/lora.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/kernels/vhead_bitplane_sycl.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/qsa_decode_attn_multi.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::core {
namespace {
bool sycl_mirror_adapt() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_SYCL_MIRROR_ADAPT");
        return v && v[0] == '1';
    }();
    return enabled;
}
bool sycl_no_graph_on() {
    const char* v = std::getenv("STRATA_SYCL_NO_GRAPH");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
bool verify_eager_on() {
    return std::getenv("STRATA_VERIFY_EAGER") != nullptr || sycl_no_graph_on();
}
class ExpertRouteCount;
void count_expert_routes(sycl::queue* q, const int32_t* ids, int entries,
                         int layer, int experts, uint32_t* counts) {
    q->parallel_for<ExpertRouteCount>(
        sycl::nd_range<1>((entries + 31) / 32 * 32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const int i = (int)item.get_global_id(0);
            if (i < entries) {
                const int expert = ids[i];
                if (expert >= 0 && expert < experts) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::device, sycl::access::address_space::global_space>
                        count(counts[layer * experts + expert]);
                    count.fetch_add(1);
                }
            }
        });
}

#ifdef STRATA_SYCL_WORKLOAD_TRACE
// Diagnostic graph copies preserve the actual per-layer plan before its shared
// scratch is reused. CPU reads them only after the existing end-window wait.
struct RoutingAudit {
    int32_t* snapshots = nullptr;
    FILE* output = nullptr;
    int64_t words = 0, layers = 0;
    sycl::queue* queue = nullptr;
    RoutingAudit(int64_t nwords, int64_t nlayers, sycl::queue* stream, const char* path)
        : words(nwords), layers(nlayers), queue(stream) {
        output = std::fopen(path, "a");
        if (!output) throw std::runtime_error("routing audit output unavailable");
        snapshots = sycl::malloc_host<int32_t>((size_t)words * layers * 2, *queue);
        if (!snapshots) { std::fclose(output); output = nullptr; throw std::bad_alloc(); }
        std::memset(snapshots, 0, (size_t)words * layers * 2 * sizeof(int32_t));
    }
    ~RoutingAudit() {
        if (snapshots) { try { sycl::free(snapshots, *queue); } catch (...) {} }
        if (output) std::fclose(output);
    }
    int32_t* slot(int64_t layer, int group) { return snapshots + (size_t)(layer * 2 + group) * words; }
};
std::map<const Verifier*, std::unique_ptr<RoutingAudit>> routing_audits;
#endif

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup(sycl::queue* queue) {
    static const char* v = std::getenv("STRATA_VERIFY_QDEDUP");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    // #11647: Alchemist (Arc A770, ACM != BMG) defaults STRATA_VERIFY_QDEDUP=1.
    if (queue != nullptr && strata::intel_gpu_gen(queue->get_device()) == strata::IntelGpuGen::Alchemist) return true;
    return strata::qwen4_bmg::moe() && strata::qwen4_bmg::verify(queue->get_device());
}
#ifdef STRATA_Q4S_BMG_AOT
inline bool default_gr() {
    // Explicit GR kernel choices take precedence.
    static const bool enabled = !std::getenv("STRATA_GR_MORE_GROUPS") && !std::getenv("STRATA_GR_V3") &&
        !std::getenv("STRATA_GR_NORM_SPLIT") && !std::getenv("STRATA_GR_DOWN_SLICED") &&
        !std::getenv("STRATA_GR_CACHED_NORM") && !std::getenv("STRATA_GR_LO_REUSE") &&
        !std::getenv("STRATA_GR_FUSED") && !std::getenv("STRATA_GR_LARGE_GRF") &&
        !std::getenv("STRATA_NO_MULTI_GR") && !std::getenv("STRATA_GR_DOWN_DIRECT") &&
        !std::getenv("STRATA_GR_DOWN_MAX4") && !std::getenv("STRATA_GR_REDUCE_ILP") &&
        !std::getenv("STRATA_GR_UP_COLS") && !std::getenv("STRATA_GR_UP_ILP") &&
        !std::getenv("STRATA_SYCL_GR_CACHED_NORM") && !std::getenv("STRATA_SYCL_GR_LO_ONCE") &&
        !std::getenv("STRATA_SYCL_GR_NORM_BOUNDS");
    return enabled;
}
#endif
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (arXiv 2412.00099).  The selection score of a
// resident expert gains `lambda`; the mixture weights stay the unbiased softmax renormalised over the
// picked k.  0 = off (bit-exact), 0.5 balanced, 1.5 favours the resident experts hard.
inline float g_route_prior() { static const float v = [] { const char* e = std::getenv("STRATA_ROUTE_PRIOR"); return e && e[0] ? (float) std::atof(e) : 0.0f; }(); return v; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}

// STRATA_BATCH_QSA_ATTN=1 (opt-in): a batch window's QSA selection and attention per slot instead of per row - the
// scores once per slot (its rows share its pooled keys), the top-k once for the window, the attention once for the
// window over every slot's pools (qsa_decode_attn_multi).  Each kernel's work for a row reads only that row's q, step,
// scores, selection and scratch, so the rows get the per-row calls' bits.
const bool g_batch_qsa_attn = [] {
    const bool on = env_on("STRATA_BATCH_QSA_ATTN");
    if (on) std::fprintf(stderr, "strata verify: STRATA_BATCH_QSA_ATTN=1 (batch windows: QSA selection and attention "
                                 "per slot; the same bits)\n");
    return on;
}();

// STRATA_LAYER_HASH_FILE=<path> (debug, off by default): after every CPU-expert service the host writes one text line
// "window layer rows xhash idshash whash yhash" (FNV-1a over the host-visible payload the GPU published for the CPU
// experts - the activation rows, the routed ids, the weights - and over the CPU experts' output rows).  Two runs of the
// same teacher-forced window are compared line by line: the first line that differs names the first layer whose input
// differs (CLEAN-6.0).  The activation rows are published only when a routed expert is not resident, or with
// STRATA_DOORBELL_CHECK=1 for every layer.
std::FILE* layer_hash_file() {
    static std::FILE* f = [] {
        const char* p = std::getenv("STRATA_LAYER_HASH_FILE");
        return p != nullptr && p[0] != 0 ? std::fopen(p, "w") : nullptr;
    }();
    return f;
}
uint64_t layer_hash_fnv(const void* p, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// STRATA_STATE_HASH_FILE=<path> (debug, off by default): before every window the host waits for the queue and writes
// "window gdn <ordinal> <fnv>" for every GDN layer's recurrent+conv state and "window qsa <ordinal> <fnv>" for the
// int8 K/V codes and scales of the pages the window's position already filled (page table taken as the identity),
// so two runs can be compared at the first window to see whether the prompt path left the same state (CLEAN-6.0).
std::FILE* state_hash_file() {
    static std::FILE* f = [] {
        const char* p = std::getenv("STRATA_STATE_HASH_FILE");
        return p != nullptr && p[0] != 0 ? std::fopen(p, "w") : nullptr;
    }();
    return f;
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
// STRATA_VERIFY_STEPPED=1 (opt-in, Arc A-series): see Verifier::step_hook_.  STRATA_VERIFY_PIPE=0 serves without the
// helper thread (serial segments) for A/B runs.
const bool g_stepped = env_on("STRATA_VERIFY_STEPPED");

// STRATA_PIPE_HELPER_SIBLING=1 (opt-in, stepped mode): the host thread is pinned to one logical CPU and a std::thread
// inherits that mask, so the pipelined serve's pool helper and the main thread's flag-A wait share one CPU and the
// early segment is mostly submitted only after the pool finished.  With this set the helper runs on the host CPU's SMT
// sibling instead.  -1: keep the inherited mask (unset, not pinned to one CPU, or no sibling).
int pipe_helper_cpu() {
#if defined(__linux__)
    static const int cpu = [] {
        if (!env_on("STRATA_PIPE_HELPER_SIBLING")) return -1;
        cpu_set_t s;
        CPU_ZERO(&s);
        if (pthread_getaffinity_np(pthread_self(), sizeof s, &s) != 0 || CPU_COUNT(&s) != 1) {
            std::fprintf(stderr, "strata verify: STRATA_PIPE_HELPER_SIBLING: host thread is not pinned to one CPU; unchanged\n");
            return -1;
        }
        int host = -1;
        for (int c = 0; c < CPU_SETSIZE && host < 0; ++c)
            if (CPU_ISSET(c, &s)) host = c;
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", host);
        int sib = -1;
        if (FILE* f = std::fopen(path, "r")) {
            char buf[128] = {};
            if (std::fgets(buf, sizeof buf, f) != nullptr) {
                for (char* p = buf; *p != 0 && sib < 0;) {   // "0,8" or "0-1"
                    char* end = nullptr;
                    const long a = std::strtol(p, &end, 10);
                    if (end == p) break;
                    long b = a;
                    if (*end == '-') { p = end + 1; b = std::strtol(p, &end, 10); }
                    for (long c = a; c <= b && sib < 0; ++c)
                        if (c != host) sib = (int) c;
                    p = (*end == ',') ? end + 1 : end;
                    if (*end != ',') break;
                }
            }
            std::fclose(f);
        }
        std::fprintf(stderr, "strata verify: pipelined pool helper on CPU %d (host thread CPU %d)%s\n", sib, host,
                     sib < 0 ? ": no SMT sibling, unchanged" : "");
        return sib;
    }();
    return cpu;
#else
    return -1;
#endif
}
static thread_local std::function<void()>* g_stepped_on_publish = nullptr;
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1.  Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP keeps gr_read per token;
// STRATA_HEAD_MIX_MULTI=0 does too): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// True when the GPU runs under the i915 kernel driver (Arc Alchemist: A310-A770), read from sysfs.
bool intel_i915_gpu() { return strata::intel_gpu_driver() == "i915"; }

// How long the host waits for a layer's doorbell before it gives the window up (#267).  20 s by default; the first
// window of a run on a card that JIT-compiles its kernels (no AOT: an Arc A750 needs FP64 emulation) can take longer
// to start, so STRATA_RING_TIMEOUT_S raises it.
std::chrono::seconds strata_ring_timeout() {
    static const long s = [] {
        const char* v = std::getenv("STRATA_RING_TIMEOUT_S");
        const long n = v ? std::atol(v) : 20;
        return n >= 1 ? n : 20L;
    }();
    return std::chrono::seconds(s);
}

// STRATA_VERIFY_STEPPED: no kernel of the window reads a host store while it runs, and no host reads a kernel's store
// while it runs - every flag is raised before the segment that waits on it is submitted, and the host reads a
// segment's rings and payload after the segment drained. So the window's mapped buffers need no uncached host memory
// (sycl_queue.hpp) and its doorbell publishes need no uncached payload stores (sycl_doorbell.hpp). Both cost the
// window time on an A770 (xe, Coder IQ1_M, 8K prompt): the GPU waited ~70 ms a window for the CPU with them, ~42
// without; decode 22.8-25.0 -> 26.9-28.9 tok/s. STRATA_VERIFY_HOST_UNCACHED=1 keeps both.
bool window_host_uncached() {
    static const bool v = !g_stepped || env_on("STRATA_VERIFY_HOST_UNCACHED");
    return v;
}

bool mapped(size_t bytes, void **h, void **d) try {
    /*
    DPCT1048: The original value cudaHostAllocMapped is not meaningful in the
    migrated code and was removed or replaced with 0. You may need to check the
    migrated code.
    */
    // polled by the window's kernels: uncached host memory (sycl_queue.hpp); a buffer only read or written between
    // kernels (the stepped window's payload) is ordinary host USM
    if (DPCT_CHECK_ERROR(*h = window_host_uncached() ? strata::host_malloc_polled(bytes, dpct::get_in_order_queue())
                                     : sycl::malloc_host(bytes, dpct::get_in_order_queue())) !=
        0 || *h == nullptr) return false;
    std::memset(*h, 0, bytes);
    return DPCT_CHECK_ERROR(*d = (void *)*h) == 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// #5160 test hook, compiled only into a test build (cmake -DSTRATA_SYCL_TEST_HOOKS=ON; released engines have no such switch):
// STRATA_TEST_POOL_DELAY=W:K:MS sleeps MS ms after the CPU step K of window W (0-based), so the GPU's wait on that step
// runs out with a small STRATA_SPIN_MAX.  Without the build option this is an empty function.
void test_pool_delay(int64_t window, int64_t step) {
#ifdef STRATA_SYCL_TEST_HOOKS
    static long long tw = -1, tk = -1, tms = 0;
    static const bool on = [] {
        const char* e = std::getenv("STRATA_TEST_POOL_DELAY");
        return e != nullptr && std::sscanf(e, "%lld:%lld:%lld", &tw, &tk, &tms) == 3 && tms > 0;
    }();
    if (on && window == tw && step == tk) std::this_thread::sleep_for(std::chrono::milliseconds(tms));
#else
    (void) window; (void) step;
#endif
}
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) try {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    // SYCL port: no cudaStreamQuery; a queue with nothing left to run reports ext_oneapi_empty()
    for (dpct::queue_ptr q : {cs_, copy_}) {
        if (q == nullptr) continue;
        while (!q->ext_oneapi_empty()) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
} catch (...) {
    return false;   // the runtime may already be tearing down (the watchdog's path ends the engine)
}

bool Verifier::drain_failed_window(int timeout_ms) try {
    trace_ev("DRAIN", -1, -1, timeout_ms);
    // as release_gpu_waits: every flag past every ring, so the window's remaining waits pass at once (the host has stopped
    // serving it); then the queues, bounded.  Drained: the next stage_inputs() resets the flags and re-arms the record.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (dpct::queue_ptr q : {cs_, copy_}) {
        if (q == nullptr) continue;
        while (!q->ext_oneapi_empty()) {
            if (ms_since(t0) > timeout_ms) {
                released_.store(true);   // still running: no later window may share its buffers
                trace_ev("DRAIN-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("DRAINED", -1, -1, (int64_t) ms_since(t0));
    return true;
} catch (...) {
    released_.store(true);
    return false;
}

bool Verifier::wait_failed(int64_t pos0, int T, int G, bool drain, std::string& err) {
    const WaitExpiry x = wait_record_read(h_wrec_);
    if (!x.expired()) return false;
    const bool drained = drain ? drain_failed_window(5000) : true;
    ++waits_expired;
    const int g = G > 0 ? G : 1;
    const int64_t step = x.step > 0 ? (int64_t) x.step - 1 : 0;
    const int64_t layer = (x.site == kWaitFirst) ? 1 : lb_ + step / g;
    const int grp = (int) (step % g);
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "verify: the GPU stopped waiting for %s of layer %lld (group %d, window %lld at position %lld, %d tokens, "
                  "device %d layers [%lld,%lld)): the CPU took %.0f ms, longer than the GPU's wait of %u reads; the window was "
                  "discarded%s%s%s",
                  wait_site_name(x.site), (long long) layer, grp, (long long) windows, (long long) pos0, T, device_,
                  (long long) lb_, (long long) le_, wpool_ms_, (unsigned) strata::spin_max(*cs_),
                  x.count > 1 ? (" (" + std::to_string(x.count) + " waits ran out)").c_str() : "",
                  x.epoch != wepoch_ ? " (the record carries another window's epoch)" : "",
                  drained ? "" : "; the GPU did not finish within 5 s, so this verifier takes no further windows");
    err = buf;
    trace_ev("WAIT-EXPIRED", (int64_t) x.step, layer, (int64_t) x.site);
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", ""};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}

Verifier::~Verifier() {
    // "Best-effort" has to be a body catch, not a function-try-block: if the handler of a destructor's
    // function-try-block completes normally the destructor rethrows the exception it was handed, `~Verifier` is
    // implicitly noexcept, and the rethrow therefore calls `std::terminate`.  Measured (2026-11-17) in a batch run
    // whose expert tier ran out of device memory: the engine reported the failure, returned from the request, and
    // then died *here*: `terminate called after throwing an instance of 'sycl::_V1::exception'`, exit -6
    // and a core dump; the frame was `strata::core::Verifier::~Verifier()` under a debugger on the same run.
    // The shared CUDA/HIP
    // Verifier needs no handler here (`engine/src/core/verify.cpp`): its teardown calls return errors rather
    // than throwing them.
    try {
        // SYCL port: at process exit the Level Zero context can already be gone (serve mode's end), and a
        // destructor that lets an error escape aborts the process; the waits and frees below are best-effort then.
        const Verifier* self = this;
        g_diag_verifier.compare_exchange_strong(self, nullptr);
        ep_free();
        for (auto& slot : g_live) {
            Verifier* me = this;
            slot.compare_exchange_strong(me, nullptr);
        }
        if (cs_) cs_->wait();
        vhead_bp_.reset();
#ifdef STRATA_Q4_LITE
        if (greedy_head_) { sycl::free(greedy_head_, *cs_); greedy_head_ = nullptr; }
        if (gdn_history_) { sycl::free(gdn_history_, *cs_); gdn_history_ = nullptr; }
        if (slot_hist_d_ != nullptr && cs_) { try { sycl::free(slot_hist_d_, *cs_); } catch (...) {} slot_hist_d_ = nullptr; }
        if (slot_hist_h_ != nullptr && cs_) { try { sycl::free(slot_hist_h_, *cs_); } catch (...) {} slot_hist_h_ = nullptr; }
        if (hand_in_local_ != nullptr && cs_) { try { strata::host_free_polled(hand_in_local_, *cs_); } catch (...) {} hand_in_local_ = nullptr; }
        if (hand_out_local_ != nullptr && cs_) { try { strata::host_free_polled(hand_out_local_, *cs_); } catch (...) {} hand_out_local_ = nullptr; }
#else
        if (slot_hist_d_ != nullptr && cs_) { try { sycl::free(slot_hist_d_, *cs_); } catch (...) {} slot_hist_d_ = nullptr; }
        if (slot_hist_h_ != nullptr && cs_) { try { sycl::free(slot_hist_h_, *cs_); } catch (...) {} slot_hist_h_ = nullptr; }
#ifdef STRATA_Q4_LITE
        if (hand_in_local_ != nullptr && cs_) { try { strata::host_free_polled(hand_in_local_, *cs_); } catch (...) {} hand_in_local_ = nullptr; }
        if (hand_out_local_ != nullptr && cs_) { try { strata::host_free_polled(hand_out_local_, *cs_); } catch (...) {} hand_out_local_ = nullptr; }
#endif
#endif
        if (sh_cs_) sh_cs_->wait();
        for (auto& e : exec_)
            if (e) delete (e);
        for (auto& e : exec_nr_)
            if (e) delete (e);
        for (auto& v : seg_)
            for (auto* e : v)
                if (e) delete e;
        if (commit_exec_) delete (commit_exec_);
#ifdef STRATA_SYCL_WORKLOAD_TRACE
        routing_audits.erase(this);
#endif
        if (expert_usage_counts_d_) sycl::free(expert_usage_counts_d_, *cs_);
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
        if (q4s_hc_ && q4s_hc_sources_.empty()) sycl::free(q4s_hc_, *cs_);
#else
        if (q4s_hc_) sycl::free(q4s_hc_, *cs_);
#endif
#endif
        for (auto& kv : exec_bm_)
            if (kv.second) delete (kv.second);
        for (auto& kv : commit_bm_)
            if (kv.second) delete (kv.second);
        for (const auto& [native, packed] : qwen4_decode_packed_) {
            kernels::native_q8_0_packed_unregister(native);
            sycl::free(packed, *cs_);
        }
        if (qwen4_hc_up_) sycl::free(qwen4_hc_up_, *cs_);
        if (qwen4_hc_down_) sycl::free(qwen4_hc_down_, *cs_);
        for (auto& kv : exec_b70_plain_)
            if (kv.second) delete (kv.second);
        for (auto& kv : exec_b70_spec_)
            if (kv.second) delete (kv.second);
        for (auto& kv : commit_b70_spec_)
            if (kv.second) delete (kv.second);
        if (slot_gdn_d_) sycl::free(slot_gdn_d_, dpct::get_in_order_queue());
        if (slot_ple_d_) sycl::free(slot_ple_d_, dpct::get_in_order_queue());
        if (slot_qsa_d_) sycl::free(slot_qsa_d_, dpct::get_in_order_queue());
        if (d_brow_) sycl::free(d_brow_, dpct::get_in_order_queue());
        void* b70_hosts[] = {h_brow_, h_gslot_, h_gfirst_, h_gntok_, h_ngrp_};
        for (void* h : b70_hosts)
            if (h) strata::host_free_polled(h, dpct::get_in_order_queue());
        if (arena_b_) sycl::free(arena_b_, dpct::get_in_order_queue());
        if (h_commitb_) sycl::free(h_commitb_, dpct::get_in_order_queue());
        if (qcnt_) sycl::free(qcnt_, dpct::get_in_order_queue());
        strata::kernels::qwen4_xe2_w3_release();
        // (a verifier whose init stopped before it made its own queues still holds the process's default queue in all three (cs_, sh_cs_, copy_): that one is never ours to destroy -
        // destroying it took the next verifier's wait down with a SIGSEGV in urQueueFinish when a start was refused for lack of VRAM)
        if (cs_ && cs_ != ext_stream_ && cs_ != &dpct::get_in_order_queue()) dpct::get_current_device().destroy_queue(
            cs_); // set_stream: the stage's stream, shared, not ours
        if (sh_cs_ && sh_cs_ != cs_ && sh_cs_ != &dpct::get_in_order_queue()) dpct::get_current_device().destroy_queue(sh_cs_);
        if (copy_) { copy_->wait(); if (copy_ != &dpct::get_in_order_queue()) dpct::get_current_device().destroy_queue(copy_); }   // (the default one when init never made the copy stream)
        if (commit_done_) dpct::destroy_event(commit_done_);
        if (ev_done_) dpct::destroy_event(ev_done_);
        if (ev_commit_) dpct::destroy_event(ev_commit_);
        if (prof_pin_) sycl::free(prof_pin_, dpct::get_in_order_queue());
        if (ev_fork_) dpct::destroy_event(ev_fork_);
        if (ev_join_) dpct::destroy_event(ev_join_);
        if (tap_dev_) sycl::free(tap_dev_, dpct::get_in_order_queue());
        if (arena_) sycl::free(arena_, dpct::get_in_order_queue());
        void* hosts[] = {h_tok_, h_step_, h_pos_, h_tok_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                         h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_wrec_};
        for (void* h : hosts)
            if (h) strata::host_free_polled(h, dpct::get_in_order_queue());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata verify: teardown took a device error: %s (the engine was already ending; the error either surfaced from an earlier failure or is this teardown call's own)\n", e.what());
        std::fflush(stderr);
    } catch (...) {
        std::fprintf(stderr, "strata verify: teardown took an unknown device error (the engine was already ending)\n");
        std::fflush(stderr);
    }
}

#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
// Prompt and verifier execute serially in the single-client Q4S path.
// The verifier borrows this storage between prompts. Keep BF16 as the
// fallback whenever even one exponent group cannot be packed losslessly.
void Verifier::prepare_workspace_hc(void* storage, size_t bytes) {
    using namespace strata::kernels::q4s_hc;
    if (!storage || q4s_hc_ || !wt_ || !g_ || !cs_ || !cs_->is_in_order() ||
        !qwen4_bmg::partial_q4s() || !default_gr() || prof_on_ || g_stepped || qcnt_ ||
        2 * g_->n_layers != workspace_banks || g_->n_embd != 2048 || g_->hc != 4 ||
        g_->hc_lr != 256 || bytes < workspace_banks * bank_bytes) return;
    std::vector<const uint16_t*> sources;
    sources.reserve(3 * workspace_banks);
    for (int bank = 0; bank < workspace_banks; ++bank) {
        const LayerView layer(*wt_, bank / 2);
        auto add = [&](const char* name, int cols, int rows) {
            const std::string prefix = bank % 2 ? "hc_ffn_" : "hc_attn_";
            const auto* w = layer.get((prefix + name).c_str());
            if (!w || !w->data || w->kind != WeightKind::Bf16InF32 || w->ne0 != cols || w->ne1 != rows ||
                w->ne2 != 0 || w->hc_q8 || w->q8_scale || (reinterpret_cast<uintptr_t>(w->data) & 15)) return false;
            sources.push_back(reinterpret_cast<const uint16_t*>(w->data));
            return true;
        };
        if (!add("down.weight", 8192, 256) || !add("inject.weight", 8192, 4) || !add("up.weight", 256, 8192)) return;
    }
    auto* dst = static_cast<uint8_t*>(storage);
    auto release = [&](int* p) { sycl::free(p, *cs_); };
    std::unique_ptr<int, decltype(release)> flag(nullptr, release);
    try {
        flag.reset(sycl::malloc_device<int>(1, *cs_));
    } catch (const sycl::exception& ex) {
        if (ex.code() == sycl::errc::memory_allocation) return;
        throw;
    }
    if (!flag) return;
    cs_->memset(flag.get(), 0, sizeof(int));
    pack_workspace<true>(*cs_, sources.data(), dst, flag.get());
    int invalid = 1;
    cs_->memcpy(&invalid, flag.get(), sizeof(int)).wait_and_throw();
    if (invalid) return;
    q4s_hc_sources_ = std::move(sources);
    q4s_hc_epoch_ = qwen4_bmg::q4s_workspace_epoch.load(std::memory_order_relaxed);
    q4s_hc_ = dst;
    std::fprintf(stderr, "strata verify: Q4S workspace HC active\n");
}

#endif
void Verifier::prepare_q4s_hc(size_t spare_bytes) {
    using namespace strata::kernels::q4s_hc;
    if (q4s_hc_ || !ar_on() || !default_gr() || prof_on_ || g_stepped || qcnt_ || !wt_ || !g_ ||
        !strata::kernels::cpu::expert_layout().sk || g_->n_embd != 2048 || g_->hc != 4 || g_->hc_lr != 256)
        return;
    const size_t bytes = size_t(2 * g_->n_layers) * bank_bytes;
    if (bytes > spare_bytes) return;
    // Keep the original BF16 weights for prefill and for outlier groups.
    size_t raw_groups = 0;
    auto release = [&](uint8_t* ptr) { sycl::free(ptr, *cs_); };
    std::unique_ptr<uint8_t, decltype(release)> slab(nullptr, release);
    try {
        std::vector<uint16_t> source(hc_up_elements);
        std::vector<uint8_t> image(bank_bytes);
        for (int64_t l = 0; l < g_->n_layers; ++l) {
            const LayerView layer(*wt_, l);
            for (int half = 0; half < 2; ++half) {
                auto pack = [&]<bool Striped>(const char* suffix, int cols, int rows, size_t offset) {
                    const auto* w = layer.get((std::string(half ? "hc_ffn_" : "hc_attn_") + suffix).c_str());
                    if (!w || !w->data || w->kind != WeightKind::Bf16InF32 || w->ne0 != cols ||
                        w->ne1 != rows || w->ne2 != 0 || w->hc_q8 || w->q8_scale) return false;
                    const size_t count = size_t(cols) * rows;
                    cs_->memcpy(source.data(), w->data, count * sizeof(uint16_t)).wait_and_throw();
                    return pack_hc_weight<Striped>(source.data(), count, image.data() + offset, &raw_groups);
                };
                if (!pack.template operator()<true>("down.weight", 8192, 256, 0) ||
                    !pack.template operator()<true>("inject.weight", 8192, 4, hc_down_packed_bytes) ||
                    !pack.template operator()<false>("up.weight", 256, 8192, hc_down_inject_packed_bytes)) {
                    std::fprintf(stderr, "strata verify: Q4S HC keeps BF16, unsupported exponent\n");
                    return;
                }
                if (!slab) {
                    slab.reset(sycl::malloc_device<uint8_t>(bytes, *cs_));
                    if (!slab) return;
                }
                cs_->memcpy(slab.get() + (2 * l + half) * bank_bytes, image.data(), bank_bytes).wait_and_throw();
            }
        }
    } catch (const std::bad_alloc&) {
        return;
    } catch (const sycl::exception& e) {
        if (e.code() != sycl::errc::memory_allocation) throw;
        return;
    }
    q4s_hc_ = slab.release();
    q4s_hc_mixed_ = raw_groups != 0;
    std::fprintf(stderr, "strata verify: Q4S HC lossless BF16 exponent packing, %.1f MiB, %zu original groups\n",
                 double(bytes) / (1024 * 1024), raw_groups);
}
#endif

#ifdef STRATA_Q4_LITE
void Verifier::pack_qwen4_greedy_head(size_t reserve_bytes) {
    // Honor explicit bitplane, Wave-4 head (faster on >=20 GiB B70/B60 by +3-4% ABBA), or opt-out env flags.
    const char* gh_env = std::getenv("STRATA_QWEN4_BMG_GREEDY_HEAD");
    if (gh_env && gh_env[0] == '0') return;
    if (std::getenv("STRATA_B70_VHEAD") || std::getenv("STRATA_B70_VHEAD_Q6") || vhead_bp_ ||
        std::getenv("STRATA_LOGITS_DUMP") || std::getenv("STRATA_DBG_NAN")) return;
    if (greedy_head_ || !cs_ || !cs_->is_in_order() || !all_resident_ ||
        ep_on() || next_ || !qwen4_bmg::resident() ||
        !strata::kqp_b70::enabled(cs_->get_device()) || !qwen4_bmg::verify(cs_->get_device()) || !head_ || !head_->loaded() || head_->type() != 14 || !g_ ||
        g_->n_embd != 2048 || n_vocab_ != kernels::qwen4_greedy::vocab ||
        !kernels::native_q6_k_is_planar(head_->weights()))
        return;
    // Skip duplicate 242.6 MiB allocation when Wave-4 fused LM head is already active on this queue.
    if (kernels::qwen4_xe2_w4_head_ready(head_->type(), head_->weights(), (int) n_vocab_, (int) g_->n_embd, 1, cs_))
        return;
    constexpr size_t bytes = kernels::qwen4_greedy::bytes;
    const size_t free_b = device_free_bytes();
    if (!kernels::qwen4_greedy::fits(free_b, reserve_bytes)) {
        constexpr size_t workspace = size_t{512} << 20;
        const size_t keep = std::max(reserve_bytes, workspace);
        std::fprintf(stderr,
                     "strata verify: Qwen4 Q6_K greedy head skipped: %zu MiB free, "
                     "%zu MiB needed with %zu MiB reserve\n",
                     free_b >> 20,
                     (bytes + keep + ((size_t{1} << 20) - 1)) >> 20,
                     keep >> 20);
        return;
    }
    uint8_t* upper = nullptr;
    try {
        upper = sycl::aligned_alloc_device<uint8_t>(128, bytes, *cs_);
    } catch (const std::bad_alloc&) {
        return;
    } catch (const sycl::exception& e) {
        if (e.code() != sycl::errc::memory_allocation) throw;
    }
    if (!upper) return;
    try {
        if (!kernels::qwen4_greedy::prepare(head_->weights(), upper, greedy_scale_, *cs_)) {
            sycl::free(upper, *cs_);
            return;
        }
    } catch (...) {
        cs_->wait();
        sycl::free(upper, *cs_);
        throw;
    }
    greedy_head_ = upper;
    std::fprintf(stderr, "strata: Qwen4 full-vocabulary Q6 argmax upper bounds (%.1f MiB)\n",
                 double(bytes) / (1024.0 * 1024.0));
}

#endif
#ifdef STRATA_Q4_LITE
void Verifier::pack_qwen4_shared_and_head(size_t reserve_bytes) {
    if ((!all_resident_ && !qwen4_bmg::resident()) || !qwen4_bmg::verify(cs_->get_device())) return;
    const char* shared_stream = std::getenv("STRATA_SH_STREAM");
    const bool want_moe = qwen4_bmg::moe() && (!shared_stream || shared_stream[0] == '0');

    // Pack the 120 shared-expert Q8_0 matrices (~127.5 MiB) FIRST before optional head/HC/GDN copies
    // (#12646): this single pack unlocks the fused shared+routed K-quant decode path (+9-10% decode).
    if (want_moe) {
        if (kernels::native_q8_0_packed_enabled()) {
            qwen4_shared_packed_ = true;
        } else {
            constexpr size_t workspace = size_t{512} << 20;
            const size_t keep = std::max(reserve_bytes, workspace);
            const size_t free = device_free_bytes();
            size_t budget = free > keep ? free - keep : 0;
            size_t shared_need = 0;
            bool all_eligible = true;
            for (int64_t l = 0; l < g_->n_layers && all_eligible; ++l) {
                const LayerView v(*wt_, l);
                for (const char* name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
                    const WeightRef* w = v.get(name);
                    if (!w || !w->native_data || w->native_type != 8 ||
                        kernels::b60_has_mtp_q8_cache(w->native_data) ||
                        !kernels::native_q8_0_packed_eligible(w->ne0, w->ne1)) {
                        all_eligible = false;
                        break;
                    }
                    shared_need += kernels::native_mmvq_weight_bytes(8, w->ne0, w->ne1);
                }
            }
            if (!all_eligible) {
                qwen4_shared_packed_ = false;
            } else if (shared_need > budget) {
                qwen4_shared_packed_ = false;
                std::fprintf(stderr,
                             "strata verify: Qwen4 fused shared+routed expert decode skipped: "
                             "%zu MiB free, %zu MiB needed with %zu MiB reserve\n",
                             free >> 20,
                             (shared_need + keep + ((size_t{1} << 20) - 1)) >> 20,
                             keep >> 20);
            } else {
                const auto pack = [&](const WeightRef* w) {
                    const size_t bytes = kernels::native_mmvq_weight_bytes(8, w->ne0, w->ne1);
                    if (bytes > budget) return false;
                    std::vector<uint8_t> original(bytes), packed(bytes);
                    uint8_t* dev = nullptr;
                    try {
                        dev = sycl::aligned_alloc_device<uint8_t>(64, bytes, *cs_);
                    } catch (const sycl::exception& e) {
                        if (e.code() != sycl::errc::memory_allocation) throw;
                    }
                    if (!dev) return false;
                    try {
                        cs_->memcpy(original.data(), w->native_data, bytes).wait_and_throw();
                        kernels::native_q8_0_pack_host(original.data(), packed.data(), w->ne0, w->ne1);
                        cs_->memcpy(dev, packed.data(), bytes).wait_and_throw();
                        qwen4_decode_packed_.emplace_back(w->native_data, dev);
                        kernels::native_q8_0_packed_register(w->native_data, dev, w->ne0, w->ne1);
                    } catch (...) {
                        if (!qwen4_decode_packed_.empty() && qwen4_decode_packed_.back().second == dev)
                            qwen4_decode_packed_.pop_back();
                        sycl::free(dev, *cs_);
                        throw;
                    }
                    budget -= bytes;
                    return true;
                };
                qwen4_shared_packed_ = true;
                for (int64_t l = 0; l < g_->n_layers; ++l) {
                    const LayerView v(*wt_, l);
                    if (!pack(v.get("ffn_gate_shexp.weight")) || !pack(v.get("ffn_up_shexp.weight")) ||
                        !pack(v.get("ffn_down_shexp.weight"))) {
                        qwen4_shared_packed_ = false;
                        break;
                    }
                }
                if (!qwen4_shared_packed_) {
                    for (const auto& [native, packed] : qwen4_decode_packed_) {
                        kernels::native_q8_0_packed_unregister(native);
                        sycl::free(packed, *cs_);
                    }
                    qwen4_decode_packed_.clear();
                    std::fprintf(stderr,
                                 "strata verify: Qwen4 fused shared+routed expert decode skipped: "
                                 "allocation failed (%zu MiB free, %zu MiB needed with %zu MiB reserve)\n",
                                 free >> 20,
                                 (shared_need + keep + ((size_t{1} << 20) - 1)) >> 20,
                                 keep >> 20);
                }
            }
        }
    }

    pack_qwen4_greedy_head(reserve_bytes);
}

void Verifier::pack_qwen4_gdn_decode_weights(size_t reserve_bytes) {
    if ((!all_resident_ && !qwen4_bmg::resident()) || !qwen4_bmg::verify(cs_->get_device())) return;
    const bool want_gdn = qwen4_bmg::dense_gdn();
    if (want_gdn && !kernels::native_q8_0_packed_enabled()) {
        constexpr size_t workspace = size_t{512} << 20;
        // Leave 16 MiB headroom above keep so #11970 prepare_qwen4_gdn (~7.5 MiB) is never starved
        // by packing one extra best-effort GDN projection layer (#12646).
        constexpr size_t gdn_deferred_headroom = size_t{16} << 20;
        const size_t keep = std::max(reserve_bytes, workspace) + gdn_deferred_headroom;
        const size_t free = device_free_bytes();
        size_t budget = free > keep ? free - keep : 0;
        const auto pack = [&](const WeightRef* w) {
            if (!w || !w->native_data || w->native_type != 8 || kernels::b60_has_mtp_q8_cache(w->native_data) ||
                !kernels::native_q8_0_packed_eligible(w->ne0, w->ne1)) return false;
            const size_t bytes = kernels::native_mmvq_weight_bytes(8, w->ne0, w->ne1);
            if (bytes > budget) return false;
            std::vector<uint8_t> original(bytes), packed(bytes);
            uint8_t* dev = nullptr;
            try {
                dev = sycl::aligned_alloc_device<uint8_t>(64, bytes, *cs_);
            } catch (const sycl::exception& e) {
                if (e.code() != sycl::errc::memory_allocation) throw;
            }
            if (!dev) return false;
            try {
                cs_->memcpy(original.data(), w->native_data, bytes).wait_and_throw();
                kernels::native_q8_0_pack_host(original.data(), packed.data(), w->ne0, w->ne1);
                cs_->memcpy(dev, packed.data(), bytes).wait_and_throw();
                qwen4_decode_packed_.emplace_back(w->native_data, dev);
                kernels::native_q8_0_packed_register(w->native_data, dev, w->ne0, w->ne1);
            } catch (...) {
                if (!qwen4_decode_packed_.empty() && qwen4_decode_packed_.back().second == dev)
                    qwen4_decode_packed_.pop_back();
                sycl::free(dev, *cs_);
                throw;
            }
            budget -= bytes;
            return true;
        };
        for (int64_t l = 0; l < g_->n_layers; ++l) {
            const LayerView v(*wt_, l);
            const auto* qkv = v.get("attn_qkv.weight");
            const auto* gate = v.get("attn_gate.weight");
            if (!qkv || !gate || qkv->native_type != 8 || gate->native_type != 8) continue;
            const size_t bytes = kernels::native_mmvq_weight_bytes(8, qkv->ne0, qkv->ne1) +
                                 kernels::native_mmvq_weight_bytes(8, gate->ne0, gate->ne1);
            if (bytes <= budget && pack(qkv)) pack(gate);
        }
    }
    if (!qwen4_decode_packed_.empty())
        std::fprintf(stderr, "strata: packed %zu resident Qwen4 Q8_0 decode projections\n", qwen4_decode_packed_.size());
}

void Verifier::pack_qwen4_decode_weights(size_t reserve_bytes) {
    pack_qwen4_shared_and_head(reserve_bytes);
    pack_qwen4_gdn_decode_weights(reserve_bytes);
}
#else
void Verifier::pack_qwen4_decode_weights(size_t reserve_bytes) {
    if ((!all_resident_ && !qwen4_bmg::resident()) || !qwen4_bmg::verify(cs_->get_device())) return;
    const char* shared_stream = std::getenv("STRATA_SH_STREAM");
    const bool want_moe = qwen4_bmg::moe() && (!shared_stream || shared_stream[0] == '0');
    const bool want_gdn = qwen4_bmg::dense_gdn();
    if (!want_moe && !want_gdn) return;

    // Explicit STRATA_Q8_PACKED already registered eligible tensors in the loader.
    if (kernels::native_q8_0_packed_enabled()) {
        qwen4_shared_packed_ = want_moe;
        return;
    }
    constexpr size_t workspace = size_t{512} << 20;
    const size_t keep = std::max(reserve_bytes, workspace);
    size_t free = device_free_bytes();
    size_t budget = free > keep ? free - keep : 0;
    const auto pack = [&](const WeightRef* w) {
        if (!w || !w->native_data || w->native_type != 8 || kernels::b60_has_mtp_q8_cache(w->native_data) ||
            !kernels::native_q8_0_packed_eligible(w->ne0, w->ne1)) return false;
        const size_t bytes = kernels::native_mmvq_weight_bytes(8, w->ne0, w->ne1);
        if (bytes > budget) return false;
        std::vector<uint8_t> original(bytes), packed(bytes);
        uint8_t* dev = nullptr;
        try {
            dev = sycl::aligned_alloc_device<uint8_t>(64, bytes, *cs_);
        } catch (const sycl::exception& e) {
            if (e.code() != sycl::errc::memory_allocation) throw;
        }
        if (!dev) return false;
        try {
            cs_->memcpy(original.data(), w->native_data, bytes).wait_and_throw();
            kernels::native_q8_0_pack_host(original.data(), packed.data(), w->ne0, w->ne1);
            cs_->memcpy(dev, packed.data(), bytes).wait_and_throw();
            qwen4_decode_packed_.emplace_back(w->native_data, dev);
            kernels::native_q8_0_packed_register(w->native_data, dev, w->ne0, w->ne1);
        } catch (...) {
            if (!qwen4_decode_packed_.empty() && qwen4_decode_packed_.back().second == dev)
                qwen4_decode_packed_.pop_back();
            sycl::free(dev, *cs_);
            throw;
        }
        budget -= bytes;
        return true;
    };
    if (want_moe) {
        qwen4_shared_packed_ = true;
        for (int64_t l = 0; l < g_->n_layers; ++l) {
            const LayerView v(*wt_, l);
            if (!pack(v.get("ffn_gate_shexp.weight")) || !pack(v.get("ffn_up_shexp.weight")) ||
                !pack(v.get("ffn_down_shexp.weight"))) {
                qwen4_shared_packed_ = false;
                break;
            }
        }
        if (!qwen4_shared_packed_) {
            for (const auto& [native, packed] : qwen4_decode_packed_) {
                kernels::native_q8_0_packed_unregister(native);
                sycl::free(packed, *cs_);
            }
            qwen4_decode_packed_.clear();
            budget = free > keep ? free - keep : 0;
        }
    }
    if (want_gdn) {
        for (int64_t l = 0; l < g_->n_layers; ++l) {
            const LayerView v(*wt_, l);
            const auto* qkv = v.get("attn_qkv.weight");
            const auto* gate = v.get("attn_gate.weight");
            if (!qkv || !gate || qkv->native_type != 8 || gate->native_type != 8) continue;
            const size_t bytes = kernels::native_mmvq_weight_bytes(8, qkv->ne0, qkv->ne1) +
                                 kernels::native_mmvq_weight_bytes(8, gate->ne0, gate->ne1);
            if (bytes <= budget && pack(qkv)) pack(gate);
        }
    }
    if (!qwen4_decode_packed_.empty())
        std::fprintf(stderr, "strata: packed %zu resident Qwen4 Q8_0 decode projections\n", qwen4_decode_packed_.size());
}
#endif

void Verifier::pack_qwen4_hc_weights(size_t reserve_bytes, bool owned_prefill) {
    using namespace strata::qwen4_bmg;
    if (!hc() || !verify(cs_->get_device()) || g_->hc_lr != hc_up_columns ||
        g_->hc != hc_streams || g_->hc * g_->n_embd != hc_up_rows) return;
    if (const char* env = std::getenv("STRATA_SYCL_QWEN4_HC_PACK"); env && env[0] == '0') return;
    if (NativeDense::hc_q8_requested() && g_->n_layers > 0) {
        const LayerView v0(*wt_, 0);
        const WeightRef* d0 = v0.get("hc_attn_down.weight");
        const WeightRef* u0 = v0.get("hc_attn_up.weight");
        if (d0 && u0 && d0->hc_q8 && u0->hc_q8) {
            std::fprintf(stderr, "strata verify: STRATA_HC_Q8=1 dual-Q8_0 HC active; skipping redundant packed HC slabs\n");
            return;
        }
    }

    struct Matrix {
        const char* attn;
        const char* ffn;
        size_t columns, rows;
    };
    const bool down_q8_requested = qwen4_bmg::hc();
#ifdef STRATA_Q4_LITE
    const bool column_tiles = down_q8_requested && strata::kqp_b70::enabled(cs_->get_device());
#endif
    int source_q8_matrices = 0;
    constexpr size_t late_workspace = size_t{512} << 20;
    enum class Format { Exponents, UpQ6, DownQ8 };
    auto upload = [&]<bool Striped>(std::initializer_list<Matrix> matrices, size_t stride,
                                    Format format = Format::Exponents) -> uint8_t* {
        const size_t bytes = size_t(2 * g_->n_layers) * stride;
#ifdef STRATA_Q4_LITE
        const size_t free_bytes = device_free_bytes();
#else
        size_t free_bytes = 0, total_bytes = 0;
        dpct::get_current_device().get_memory_info(free_bytes, total_bytes);
#endif
        size_t keep = reserve_bytes + late_workspace;
        // Owned prefill, KV, verifier and drafter are already allocated at this call site, and when
        // Qwen4 Battlemage packed dense bytes were deducted before expert cache sizing, the reserve
        // already covers first-use workspace without requiring a duplicate 512 MiB allowance.
        if ((format == Format::DownQ8 && owned_prefill) || qwen4_bmg::resident())
            keep = std::max(reserve_bytes, late_workspace);
        (void)owned_prefill;
        if (free_bytes < keep || bytes > free_bytes - keep) {
            if (format == Format::DownQ8)
                std::fprintf(stderr, "strata verify: Qwen4 Q8 HC down/inject skipped: %zu MiB free, "
                                     "%zu MiB needed with reserve\n",
                             free_bytes >> 20, (bytes + keep + ((size_t{1} << 20) - 1)) >> 20);
            return nullptr;
        }

        // Publish a slab only after every matrix is packed and uploaded.
        uint8_t* device = nullptr;
        try {
            std::vector<uint16_t> bf16(hc_up_elements);
            std::vector<uint8_t> packed(stride);
            std::vector<uint8_t> raw_q8;
            device = sycl::malloc_device<uint8_t>(bytes, *cs_);
            if (!device) throw std::bad_alloc();
            for (int64_t l = 0; l < g_->n_layers; ++l) {
                const LayerView view(*wt_, l);
                for (int half = 0; half < 2; ++half) {
                    size_t offset = 0;
                    for (const auto& matrix : matrices) {
                        const WeightRef* w = view.get(half == 0 ? matrix.attn : matrix.ffn);
                        if (!w || !w->data || w->kind != WeightKind::Bf16InF32 ||
                            (w->hc_q8 && !(Striped && down_q8_requested)) || w->q8_scale ||
                            w->ne0 != matrix.columns || w->ne1 != matrix.rows || w->ne2 != 0)
                            throw std::runtime_error("unsupported HC weight tensor");
                        const size_t elements = matrix.columns * matrix.rows;
                        cs_->memcpy(bf16.data(), w->data, elements * sizeof(uint16_t)).wait_and_throw();
                        bool encoded;
                        if (format == Format::DownQ8) {
                            if (w->hc_q8) {
                                raw_q8.resize(hc_q8_bytes(elements));
                                cs_->memcpy(raw_q8.data(), w->hc_q8, raw_q8.size()).wait_and_throw();
                            }
                            encoded = pack_hc_down_q8(bf16.data(), elements, w->hc_q8 ? raw_q8.data() : nullptr,
                                                     packed.data() + offset);
                            source_q8_matrices += int(w->hc_q8 != nullptr);
                        } else if (format == Format::UpQ6)
#ifdef STRATA_Q4_LITE
                            encoded = pack_hc_up_q6(bf16.data(), elements, packed.data() + offset, column_tiles);
#else
                            encoded = pack_hc_up_q6(bf16.data(), elements, packed.data() + offset);
#endif
                        else
                            encoded = pack_hc_weight<Striped>(bf16.data(), elements, packed.data() + offset);
                        if (!encoded)
                            throw std::runtime_error("HC weight cannot be packed losslessly");
#ifdef STRATA_Q4_LITE
                        offset += format == Format::DownQ8 ? hc_q8_bytes(elements) :
                            format == Format::UpQ6 ? (column_tiles ? hc_up_column_bytes : elements) :
                            hc_packed_bytes(elements, Striped ? hc_down_exponent_group : hc_exponent_group);
#else
                        offset += format == Format::DownQ8 ? hc_q8_bytes(elements) : format == Format::UpQ6 ? elements
                            : hc_packed_bytes(elements, Striped ? hc_down_exponent_group : hc_exponent_group);
#endif
                    }
                    cs_->memcpy(device + (2 * l + half) * stride, packed.data(), stride).wait_and_throw();
                }
            }
        } catch (const std::exception& error) {
            if (format == Format::DownQ8)
                std::fprintf(stderr, "strata verify: Qwen4 Q8 HC down/inject skipped: %s\n", error.what());
            if (device) {
                try { sycl::free(device, *cs_); } catch (const sycl::exception&) {}
            }
            return nullptr;
        }
        return device;
    };

#ifdef STRATA_Q4_LITE
    const size_t up_stride = column_tiles ? hc_up_column_bytes : hc_up_elements;
#endif
    if (!qwen4_hc_up_) {
        const std::initializer_list<Matrix> up{{"hc_attn_up.weight", "hc_ffn_up.weight", hc_up_columns, hc_up_rows}};
        if (qwen4_bmg::iq4()) {
#ifdef STRATA_Q4_LITE
            qwen4_hc_up_ = upload.template operator()<false>(up, up_stride, Format::UpQ6);
#else
            qwen4_hc_up_ = upload.template operator()<false>(up, hc_up_elements, Format::UpQ6);
#endif
            qwen4_hc_up_q6_ = qwen4_hc_up_ != nullptr;
#ifdef STRATA_Q4_LITE
            qwen4_hc_columns_ = qwen4_hc_up_q6_ && column_tiles;
#endif
        }
        if (!qwen4_hc_up_) qwen4_hc_up_ = upload.template operator()<false>(up, hc_up_packed_bytes);
        if (qwen4_hc_up_)
            std::fprintf(stderr, "strata verify: Qwen4 lossless HC up weights%s, %.1f MiB on the GPU\n",
                         qwen4_hc_up_q6_ ? " (6-bit coefficients)" : "",
#ifdef STRATA_Q4_LITE
                         double(2 * g_->n_layers * (qwen4_hc_up_q6_ ? up_stride : hc_up_packed_bytes)) / (1024.0 * 1024.0));
#else
                         double(2 * g_->n_layers * (qwen4_hc_up_q6_ ? hc_up_elements : hc_up_packed_bytes)) / (1024.0 * 1024.0));
#endif
    }
    // Check remaining capacity independently, preserving the up layout when
    // only one slab fits.
    if (!qwen4_hc_down_) {
        const std::initializer_list<Matrix> down{{"hc_attn_down.weight", "hc_ffn_down.weight", hc_up_rows, hc_up_columns},
            {"hc_attn_inject.weight", "hc_ffn_inject.weight", hc_up_rows, hc_streams}};
        if (down_q8_requested) {
            qwen4_hc_down_ = upload.template operator()<true>(down, hc_down_inject_q8_bytes, Format::DownQ8);
            qwen4_hc_down_q8_ = qwen4_hc_down_ != nullptr;
        }
        if (!qwen4_hc_down_) qwen4_hc_down_ = upload.template operator()<true>(down, hc_down_inject_packed_bytes);
        if (qwen4_hc_down_q8_)
            std::fprintf(stderr, "strata verify: Qwen4 lossless Q8 HC down/inject, %d GGUF and %d reconstructed matrices, %.1f MiB\n",
                         source_q8_matrices, int(4 * g_->n_layers) - source_q8_matrices,
                         double(2 * g_->n_layers * hc_down_inject_q8_bytes) / (1024.0 * 1024.0));
        else if (qwen4_hc_down_)
            std::fprintf(stderr, "strata verify: Qwen4 lossless HC down and inject weights, %.1f MiB on the GPU\n",
                         double(2 * g_->n_layers * hc_down_inject_packed_bytes) / (1024.0 * 1024.0));
    }
}

bool Verifier::init(const WeightTable &wt, const ModelGeometry &g,
                    SessionState &ss, const VerifyHits &hits,
                    const NativeHead *head, int max_t, std::string &err) try {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    device_ = dpct::get_current_device_id(); // a layer split's stage on another
                                             // GPU: its streams, graphs and
                                             // buffers live there
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
#ifdef STRATA_Q4_LITE
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    const auto token_words = T + size_t(!tap_req_.empty() && qwen4_bmg::resident());
    bool ok = mapped(token_words * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(T * 4, (void**) &h_tok_pos_, (void**) &m_tok_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_wrec_, (void**) &m_wrec_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // On SYCL/Level Zero each dpct device has its own sycl::context, so a hand-off buffer allocated with
    // sycl::malloc_host on another GPU's context is not mapped into this GPU's page table (copy_from_mapped
    // kernels read zeros). Allocate a per-context pinned staging buffer and memcpy on the host at stage edges.
    {
        const sycl::context cur_ctx = dpct::get_in_order_queue().get_context();
        const size_t hand_bytes = (size_t) strata::kernels::kVerifyMaxT * (size_t) Verifier::handoff_floats(g) * sizeof(float);
        void* dummy_d = nullptr;
        if (lb_ > 0 && hand_in_ != nullptr && sycl::get_pointer_type(hand_in_, cur_ctx) == sycl::usm::alloc::unknown) {
            if (!mapped(hand_bytes, (void**) &hand_in_local_, &dummy_d)) {
                err = "verify: per-stage handoff_in allocation failed";
                return false;
            }
        }
        if (le_ < g.n_layers && hand_out_ != nullptr && sycl::get_pointer_type(hand_out_, cur_ctx) == sycl::usm::alloc::unknown) {
            if (!mapped(hand_bytes, (void**) &hand_out_local_, &dummy_d)) {
                err = "verify: per-stage handoff_out allocation failed";
                return false;
            }
        }
    }
#else
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(T * 4, (void**) &h_tok_pos_, (void**) &m_tok_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_wrec_, (void**) &m_wrec_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
#ifdef STRATA_Q4_LITE
    // On SYCL/Level Zero each dpct device has its own sycl::context, so a hand-off buffer allocated with
    // sycl::malloc_host on another GPU's context is not mapped into this GPU's page table (copy_from_mapped
    // kernels read zeros). Allocate a per-context pinned staging buffer and memcpy on the host at stage edges.
    {
        const sycl::context cur_ctx = dpct::get_in_order_queue().get_context();
        const size_t hand_bytes = (size_t) strata::kernels::kVerifyMaxT * (size_t) Verifier::handoff_floats(g) * sizeof(float);
        void* dummy_d = nullptr;
        if (lb_ > 0 && hand_in_ != nullptr && sycl::get_pointer_type(hand_in_, cur_ctx) == sycl::usm::alloc::unknown) {
            if (!mapped(hand_bytes, (void**) &hand_in_local_, &dummy_d)) {
                err = "verify: per-stage handoff_in allocation failed";
                return false;
            }
        }
        if (le_ < g.n_layers && hand_out_ != nullptr && sycl::get_pointer_type(hand_out_, cur_ctx) == sycl::usm::alloc::unknown) {
            if (!mapped(hand_bytes, (void**) &hand_out_local_, &dummy_d)) {
                err = "verify: per-stage handoff_out allocation failed";
                return false;
            }
        }
    }
#endif
#endif
    // DFlash2 taps (set_taps): off, and nothing is allocated or recorded, otherwise
    if (!tap_req_.empty() && lb_ == 0 && le_ == g.n_layers) {
        const auto style = tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
        tap_layers_ = strata::core::tap_plan::stage_layers(tap_req_, style, (int) lb_, (int) le_, (int) g.n_layers);
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 || (tap_dev_ = sycl::malloc_device<float>((size_t) T * nt * N, dpct::get_in_order_queue())) == nullptr) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        tap_on_ = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
#if defined(STRATA_HAVE_Q4S)
    bool q4s_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        q4s_any = lay.sk;
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) {
            had_gu_any = had_gu_any || lay.fmt[l].had_gu;
            q4s_any = q4s_any || (lay.fmt[l].gu_type == strata::core::kNativeTypeQ4s);
        }
    }
    if (q4s_any && !strata::kernels::q4s_init(dpct::get_in_order_queue())) {
        err = "verify: q4s_init failed";
        return false;
#else
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
#endif
    }
    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
#ifdef STRATA_Q4_LITE
        tok_ = b.take<int32_t>(token_words); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
#else
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
#endif
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); tok_pos_ = b.take<int32_t>(T); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        ab_alpha_ = b.take<float>(T * HV); ab_beta_ = b.take<float>(T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
#if defined(STRATA_HAVE_Q4S)
        q4s_xr_ = q4s_any ? b.take<float>(T * N) : nullptr;
        q4s_gu_ = q4s_any ? b.take<float>(T * K * (uint64_t) (2 * g.n_ff)) : nullptr;
        q4s_act_ = q4s_any ? b.take<float>(T * K * (uint64_t) g.n_ff) : nullptr;
#endif
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
    };
    Bump count;
    carve(count);
    if (DPCT_CHECK_ERROR(arena_ = (void *)strata::malloc_device_guarded(
                             count.used, dpct::get_in_order_queue())) != 0) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    strata::big_fill_zero(dpct::get_in_order_queue(), arena_, count.used);
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        if (DPCT_CHECK_ERROR(prof_ = (unsigned long long *)sycl::malloc_device(
                                 np * 8, dpct::get_in_order_queue())) != 0) {
            prof_on_ = false; prof_ = nullptr;
        } else {
            dpct::get_in_order_queue().memset(prof_, 0, np * 8).wait();
            prof_h_.assign(np, 0);
        }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                 .memcpy(one_, &one, sizeof one)
                                 .wait()) != 0) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    /*
    DPCT1025: The SYCL queue is created ignoring the flag and priority
    options.
    */
    if (DPCT_CHECK_ERROR(
            copy_ = dpct::get_current_device().create_queue(true)) != 0) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ =
        ext_stream_; // set_stream (pipelined windows): the stage's shared
                     // stream
    /*
    DPCT1025: The SYCL queue is created ignoring the flag and priority
    options.
    */
    else if (DPCT_CHECK_ERROR(
                 cs_ = dpct::get_current_device().create_queue(true)) != 0)
        cs_ = &dpct::get_in_order_queue();
    /*
    DPCT1025: The SYCL queue is created ignoring the flag and priority
    options.
    */
    if (cs_ == &dpct::get_in_order_queue() ||
        DPCT_CHECK_ERROR(
            sh_cs_ = dpct::get_current_device().create_queue(true)) != 0) {
        err = "verify: stream create failed";
        return false;
    }
    if (std::getenv("STRATA_VERIFY_DEBUG") != nullptr) {
        // SYCL: a queue belongs to one context, so ev_fork_/ev_join_ (recorded on cs_) can only be waited on by
        // sh_cs_ when the two streams are the same card.  Print both, and whether the streams are the shared ones.
        auto dn = [](dpct::queue_ptr q) -> std::string {
            if (q == nullptr) return "<null>";
            try { return q->get_device().get_info<sycl::info::device::name>(); } catch (...) { return "<no device>"; }
        };
        std::fprintf(stderr, "strata verify: init device %d, cs '%s', sh_cs '%s', ext_stream %s, copy '%s'\n",
                     device_, dn(cs_).c_str(), dn(sh_cs_).c_str(),
                     ext_stream_ == nullptr ? "none" : dn(ext_stream_).c_str(), dn(copy_).c_str());
        std::fflush(stderr);
    }
    if (DPCT_CHECK_ERROR(commit_done_ = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(ev_fork_ = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(ev_join_ = new sycl::event()) != 0) {
        err = "verify: event create failed";
        return false;
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    const int64_t i = l * g.n_expert + e;
                    if (hits.h_res[i] < 0 && !(ep_on() && ep_cfg_.h_res1 != nullptr && ep_cfg_.h_res1[i] >= 0)) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
        }
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && std::atoi(v) != 0);
    }
    // a window the host serves waits for it: with CPU-served experts (no device plan), with the device plan and non-resident
    // experts, and ALSO a stage that starts 100% resident: refresh_ar() runs its windows on the doorbell graph whenever a prompt
    // loan, a VRAM shrink or a swap takes an expert out of VRAM, and that graph asks the host at every layer (measured:
    // --layer-split 26, --max-context 65536, "100% VRAM resident" stages, a wait expired at 20,000 reads under 4 concurrent
    // extractions). None of these is the xe "every expert resident, the wait only spins in a failure" case the short bound is
    // sized for, so the bound goes up whenever the host can be asked (h_res_ present) or must be (not all resident). The flag is
    // process-wide (a stage of a --layer-split run raises it for every device) and spin_max() no longer freezes its answer.
    if (!all_resident_ || h_res_ != nullptr) strata::spin_host_waits_expected(true);
    if (!all_resident_ && !device_plan_) strata::spin_cpu_or_pipe_waits_expected(true);
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (DPCT_CHECK_ERROR(qcnt_ = sycl::malloc_device<unsigned int>(
                                 (size_t)(g.n_embd / 32),
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(
                dpct::get_in_order_queue()
                    .memset(qcnt_, 0,
                            sizeof(unsigned) * (size_t)(g.n_embd / 32))
                    .wait()) != 0) {
            /*
            DPCT1026: The call to cudaGetLastError was removed because this
            functionality is redundant in SYCL.
            */
            if (qcnt_) sycl::free(qcnt_, dpct::get_in_order_queue());
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = DPCT_CHECK_ERROR(skip_ = (uint32_t *)sycl::malloc_device(
                                       64, dpct::get_in_order_queue())) == 0 &&
                  DPCT_CHECK_ERROR(
                      dpct::get_in_order_queue().memset(skip_, 0, 64).wait()) ==
                      0;
#ifdef STRATA_Q4_LITE
        // The regular-stride plan uses the same slot addresses without a
        // second dependent device read for every routed expert.
        const bool direct = all_resident_ && qwen4_bmg::moe() &&
            qwen4_bmg::uniform_slots(hits.slot_off, hits.n_slots, hits.blob);
        if (ok2 && !direct && hits.slot_off != nullptr && hits.n_slots > 0) {
#else
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
#endif
            ok2 = DPCT_CHECK_ERROR(
                      slot_off_d_ = sycl::malloc_device<unsigned long long>(
                          (size_t)hits.n_slots, dpct::get_in_order_queue())) ==
                      0 &&
                  DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                       .memcpy(slot_off_d_, hits.slot_off,
                                               (size_t)hits.n_slots *
                                                   sizeof(unsigned long long))
                                       .wait()) == 0;
        }
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        if (!ok2) {; all_resident_ = false; device_plan_ = false; }
    }
    if (ep_on() && !ep_init(err)) return false;
    if (sycl_mirror_adapt()) {
        if (!device_plan_ || !env_on("STRATA_VERIFY_NO_HOST"))
            throw std::runtime_error("mirror adaptive expert usage requires NoHost device planning");
        expert_usage_counts_h_.assign((size_t)g.n_layers * (size_t)g.n_expert, 0);
        expert_usage_counts_d_ = sycl::malloc_device<uint32_t>(expert_usage_counts_h_.size(), *cs_);
        if (!expert_usage_counts_d_) throw std::bad_alloc();
        cs_->memset(expert_usage_counts_d_, 0, expert_usage_counts_h_.size() * sizeof(uint32_t)).wait_and_throw();
    }
#ifdef STRATA_SYCL_WORKLOAD_TRACE
    if (const char* audit = std::getenv("STRATA_SYCL_ROUTING_AUDIT_FILE"); audit && *audit) {
        if (!device_plan_) throw std::runtime_error("routing audit requires device planning");
        routing_audits[this] = std::make_unique<RoutingAudit>(plan_i32_, g.n_layers, cs_, audit);
    }
#endif
    if (std::getenv("STRATA_VERIFY_DEBUG") != nullptr) {   // SYCL port: the per-layer residual ladder (token 0)
        dbgR_ = (float*) sycl::malloc_device((size_t) g.n_layers * g.n_embd * 4, dpct::get_in_order_queue());
        dbgM_ = (float*) sycl::malloc_device((size_t) g.n_layers * g.n_embd * 4, dpct::get_in_order_queue());
    }
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    // Resident Qwen4 serving first reserves any packed decode copies from
    // the canonical GGUF blocks. Repacking the remaining tensors follows.
    if (!qwen4_bmg::resident()) strata::kernels::b60_build_dense_q8_caches();
    if (all_resident_ && !ep_on() && strata::kernels::cpu::expert_layout().native &&
        strata::kernels::qwen4_xe2_w3_moe_enabled(cs_)) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        if ((int64_t) lay.fmt.size() >= g.n_layers) {
            std::vector<strata::kernels::Qwen4W3MoeLayerDesc> w3_descs((size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                w3_descs[(size_t) l] = {lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type,
                                        (size_t) lay.fmt[(size_t) l].up_off, (size_t) lay.fmt[(size_t) l].down_off};
            }
            strata::kernels::qwen4_xe2_w3_prewarm_moe((int) g.n_layers, (int) g.n_expert, (int) g.n_expert_used,
                                                      (int) g.n_embd, (int) g.n_ff, max_t, w3_descs.data(),
                                                      hits.h_res, hits.cache_base, hits.slot_off, hits.blob, cs_);
        }
    }
#ifdef STRATA_Q4_LITE
    w4_stream_active_ = false;
    if (!all_resident_ && !ep_on() && !remote_opt_ && lb_ == 0 && le_ == g.n_layers &&
        hits.h_res != nullptr && hits.host_alias != nullptr && !expert_usage_counts_d_ &&
        strata::kernels::cpu::expert_layout().native && !strata::kernels::cpu::expert_layout().sk &&
        strata::kernels::qwen4_xe2_w4_stream_enabled(cs_)) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        if ((int64_t) lay.fmt.size() >= g.n_layers) {
            bool any_had = false;
            std::vector<strata::kernels::Qwen4W3MoeLayerDesc> w4_descs((size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (lay.fmt[(size_t) l].had_gu || lay.fmt[(size_t) l].had_d) { any_had = true; break; }
                w4_descs[(size_t) l] = {lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type,
                                        (size_t) lay.fmt[(size_t) l].up_off, (size_t) lay.fmt[(size_t) l].down_off};
            }
            if (!any_had) {
                w4_stream_active_ = strata::kernels::qwen4_xe2_w4_prewarm_stream(
                    (int) g.n_layers, (int) g.n_expert, (int) g.n_expert_used, (int) g.n_embd, (int) g.n_ff,
                    max_t, w4_descs.data(), hits.h_res, hits.cache_base, hits.slot_off, hits.blob,
                    hits.host_alias, cs_);
            }
        }
    }
#endif
    if (strata::kernels::qwen4_xe2_w3_gdn_decode_enabled(cs_) && lb_ == 0 && le_ == g.n_layers && g.ssm_d_conv == 4) {
        std::vector<strata::kernels::Qwen4W3GdnLayerDesc> gdn_descs;
        bool gdn_ok = true;
        for (int64_t l = lb_; l < le_ && gdn_ok; ++l) {
            if (is_qsa_layer(g, l)) continue;
            const LayerView lv(*wt_, l);
            const WeightRef *wc = lv.get("ssm_conv1d.weight"), *wsa = lv.get("ssm_a"),
                            *wdt = lv.get("ssm_dt.bias"), *wnm = lv.get("ssm_norm.weight");
            if (!wc || !wsa || !wdt || !wnm) { gdn_ok = false; break; }
            gdn_descs.push_back({(const float*) wc->data, (const float*) wsa->data,
                                 (const float*) wdt->data, (const float*) wnm->data});
        }
        if (gdn_ok && !gdn_descs.empty()) {
            strata::kernels::qwen4_xe2_w3_prewarm_gdn((int) gdn_descs.size(), (int) g.ssm_k_heads,
                                                      (int) g.ssm_v_heads, (int) g.ssm_state_size,
                                                      std::min(max_t, 16), gdn_descs.data(), cs_);
        }
    }
    if (strata::kernels::qwen4_xe2_w3_kvpack_enabled(cs_) && g.n_qsa_layers() > 0 &&
#ifdef STRATA_Q4_LITE
        strata::kernels::rope_scaling().type == strata::kernels::RopeScalingType::None) {
        const auto& rs = strata::kernels::rope_scaling();
        const int64_t kv_cells = (ss.qsa_states != nullptr) ? ss.qsa_states[ss.qsa_primary()].max_cells : 0;
        const int max_ctx = (int) std::max<int64_t>(262144LL, std::max<int64_t>((int64_t) rs.orig_ctx, kv_cells));
#else
        strata::kernels::rope_scaling().type == strata::kernels::RopeScalingType::None) {
        const auto& rs = strata::kernels::rope_scaling();
#ifdef STRATA_Q4_LITE
        const int64_t kv_cells = (ss.qsa_states != nullptr) ? ss.qsa_states[ss.qsa_primary()].max_cells : 0;
        const int max_ctx = (int) std::max<int64_t>(262144LL, std::max<int64_t>((int64_t) rs.orig_ctx, kv_cells));
#else
        const int max_ctx = (int) std::max<double>(262144.0, rs.orig_ctx);
#endif
#endif
        strata::kernels::qwen4_xe2_w3_prewarm_kvpack((int) g.n_rot, rs.freq_base, max_ctx, cs_);
    }
    if (strata::kernels::qwen4_xe2_w3_l0_replay_enabled(cs_)) {
        std::string w3_why;
        const bool ok_fixed = strata::kernels::qwen4_xe2_w3_replay_supported(cs_, false, &w3_why);
        std::fprintf(stderr, "strata xe2-w3: L0 replay probe fixed=%d (%s)\n", ok_fixed ? 1 : 0, w3_why.c_str());
    }
    if (last_stage() && head_ != nullptr && head_->loaded() && !strata::kernels::lora().covers(strata::kernels::LoraTarget::kHead) &&
        strata::kqp_b70::subfeature(cs_->get_device(), "STRATA_B70_VHEAD") &&
        (head_->type() == 8 ||
         (head_->type() == 14 && std::getenv("STRATA_B70_VHEAD_Q6") != nullptr &&
          std::getenv("STRATA_B70_VHEAD_Q6")[0] == '1'))) {
        const size_t bp_bytes = strata::kernels::SyclBitplaneHead::bytes_required((int) g.n_embd, (int) n_vocab_);
        const size_t free_b = core::device_free_bytes();
        if (bp_bytes > 0 && free_b > bp_bytes + (512ull << 20)) {
            auto bp = std::make_unique<strata::kernels::SyclBitplaneHead>();
            if (bp->create(head_->type(), head_->weights(),
                           strata::kernels::native_q6_k_is_planar(head_->weights()),
                           (int) g.n_embd, (int) n_vocab_, cs_)) {
                vhead_bp_ = std::move(bp);
            }
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
#ifdef STRATA_Q4_LITE
bool Verifier::record_window(int T, dpct::queue_ptr cs, std::string &err, bool* gdn_rejected) {
#else
bool Verifier::record_window(int T, dpct::queue_ptr cs, std::string &err) {
#endif
    strata::kernels::B60MainActorScope b60_actor_scope;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    // 0.1.43 (STRATA_VERIFY_LEAN=0 turns it off): with the device plan under STRATA_VERIFY_NO_HOST no host ever answers a doorbell, so
    // a layer's doorbell publish, the three flag waits, the plan copy, the PCIe-share group and its staging kernels are nodes of
    // the graph that only wait for each other or do nothing: ~9 nodes (~1.4 ms) per layer-window less.  The VRAM / mirror groups, the
    // combine and the answers are the same kernels on the same data.
    static const bool lean_env = [] { const char* v = std::getenv("STRATA_VERIFY_LEAN"); return !(v && v[0] == '0'); }();
    static const bool no_host_env = [] { const char* v = std::getenv("STRATA_VERIFY_NO_HOST"); return v && *v && std::strcmp(v, "0") != 0; }();
    // Not for a batch window (batch_rec_): unless the stage is all-resident, run_slot_rows / batch_poll wait for each
    // layer's doorbell, so a lean batch graph finishes with the ring silent ("verify batch: layer 0 never rang (graph
    // finished)", then the engine dies). Batch windows keep the doorbell nodes; the solo window stays lean.
    const bool lean = lean_env && no_host_env && device_plan_ && !batch_rec_ && !step_hook_ && !step_hook2_ && !remote_opt_ && !always_publish_ && !g_stepped;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
#ifdef STRATA_Q4_LITE
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2 && !batch_rec_) ? 2 : 1;   // a batch window is one group
    const bool self_commit = T == 1 && !batch_rec_ && !g_qfuse() && one_token_self_commit() &&
                              !self_commit_off_;   // see Verifier::commit
    // Single-row GDN commits quantize 4,096 channels with Wave-2.
    // Its FP32 division and reduction differ from the fused subgroup
    // quantizer. Keep the greedy order for every verification width.
    const bool wave2_gdn = !batch_rec_ && !g_qfuse() && one_token_self_commit() && !self_commit_off_ &&
                           qwen4_bmg::resident() && strata::kqp_b70::enabled(cs->get_device()) &&
                           b70_wave2_enabled();
#else
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2 && !batch_rec_) ? 2 : 1;   // a batch window is one group
    const bool self_commit = T == 1 && !batch_rec_ && !g_qfuse() && one_token_self_commit() &&
                              !self_commit_off_;   // see Verifier::commit
#ifdef STRATA_Q4_LITE
    // Single-row GDN commits quantize 4,096 channels with Wave-2.
    // Its FP32 division and reduction differ from the fused subgroup
    // quantizer. Keep the greedy order for every verification width.
    const bool wave2_gdn = !batch_rec_ && !g_qfuse() && one_token_self_commit() && !self_commit_off_ &&
                           qwen4_bmg::resident() && strata::kqp_b70::enabled(cs->get_device()) &&
                           b70_wave2_enabled();
#endif
#endif
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // SYCL port, STRATA_VERIFY_EAGER=1: the window runs on the queue instead of as a graph, and each stage stamp is
    // a host-side wait + clock (there is no %globaltimer here), so the existing stage profiler reports ms per stage.
    static const bool eager = verify_eager_on();
    auto stamp = [&](int64_t l, int i, int grp) {
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
        if (!prof_on_ || grp != 0) return;
        if (eager) { cs->wait(); prof_h_[(size_t) (l * kProfPer + i)] = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count(); }
        else gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    auto lfuse_on = [&](int n) {
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 &&
               shared_expert_native_bf16_enabled();
    };
    const bool merge_down_env = qwen4_shared_packed_;
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
    // Dense weights and KV do not depend on which experts happen to be in VRAM.
    // Leave host planning, the row wait and any non-solo graph unchanged.
    const bool partial = qwen4_bmg::partial_q4s() && !all_resident_ && !device_plan_ &&
        !ep_on() && !batch_rec_ && !step_hook_ && !step_hook2_ && !remote_opt_ && !always_publish_ &&
        !g_stepped && !prof_on_ && !trace_m_ && !qcnt_ && !tap_on_ && lb_ == 0 && le_ == g.n_layers &&
        G == 1 && T >= 1 && T <= 2 && K == 8 && N == 2048 && strata::kernels::cpu::expert_layout().sk;
#else
    constexpr bool partial = false;
#endif
    const bool publish_rotated = partial && !std::getenv("STRATA_DOORBELL_CHECK");
#endif
    Qwen4SharedDown merged_down[2]{};
#ifdef STRATA_Q4_LITE
    Qwen4RoutedTerms routed{};
#endif
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    if (!batch_rec_) groups_[T] = G;
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows

    // expert parallelism: both cards' first node advances their window epoch (the flags of this window carry it)
    if (ep_on()) {
        ep_bump(ep_ctr0_, cs);
        ep_bump(ep_ctr1_, ep_q_);
    }
    // ---- the window's inputs, from mapped staging
#ifdef STRATA_Q4_LITE
    copy_i32_from_mapped(tok_, m_tok_, T + int(gdn_history_ != nullptr), cs);
#else
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
#endif
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, cs);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
    copy_i32_from_mapped(tok_pos_, m_tok_pos_, T, cs);
    if (batch_rec_ && b70_indirect_batch_) {
        copy_i32_from_mapped(d_brow_, m_brow_, T, cs);
        copy_i32_from_mapped(d_gslot_, m_gslot_, T, cs);
        copy_i32_from_mapped(d_gfirst_, m_gfirst_, T, cs);
        copy_i32_from_mapped(d_gntok_, m_gntok_, T, cs);
        copy_i32_from_mapped(d_ngrp_, m_ngrp_, 1, cs);
    }
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
#ifdef STRATA_Q4_LITE
    if (lb_ > 0) {
        const float* hin = (hand_in_local_ != nullptr ? hand_in_local_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#else
    if (lb_ > 0) {
#ifdef STRATA_Q4_LITE
        const float* hin = (hand_in_local_ != nullptr ? hand_in_local_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#else
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#endif
#endif
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
#ifdef STRATA_SYCL_WORKLOAD_TRACE
        strata::workload_trace::ContextGuard layer_context(strata::workload_trace::context.position, n, l);
#endif
        strata::workload_trace::Scope layer_trace("decode.layer.pre", cs, n, N);
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            if (grp == 0) {
                // #6357: a device-planned window must also wait for this window's PLE rows
                if ((ar_on() || device_plan_) && !(batch_rec_ && b70_indirect_batch_)) wait_flag_ge(m_flag_, 1, cs, m_wrec_, kWaitFirst);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            if (batch_rec_ && b70_indirect_batch_ && ple_native_bf16_enabled() && ple_native_postops_enabled() &&
                ss.ple.w.value_bf16 != nullptr && (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr)) {
                try {
                    if (ss.ple.w.key_bf16 != nullptr) {
                        bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                                  ple_key_ + (size_t) tb * NG_HC_DIM, NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    } else {
                        native_quantize_q8_1(ple_ + (size_t) tb * N, xq_, (int) N, n, cs);
                        native_mmvq(ss.ple.w.key_native_type, ss.ple.w.key_native_data, xq_,
                                    ple_key_ + (size_t) tb * NG_HC_DIM, (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              ple_val_ + (size_t) tb * N, N, N, N, n, cs);
                    gr_write_multi(Rt(tb), bo_ + (size_t) tb * N, inj2_ + (size_t) tb * HC, gs, Rt(tb), n, cs);
                    const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
                    native_ple_postops_batch_indirect(ple_key_ + (size_t) tb * NG_HC_DIM, Rt(tb),
                                                      ple_val_ + (size_t) tb * N, slot_ple_d_, meta, n, ss.ple.w,
                                                      xn_ + (size_t) tb * NG_HC_DIM, parts_ + (size_t) tb * NG_HC_DIM,
                                                      inj_ + (size_t) tb * HC, hist_snap_ + (size_t) tb * HS,
                                                      b70_batch_self_commit_, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch indirect: ") + e.what();
                    return false;
                }
                pending = false;
            } else {
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
#ifdef STRATA_Q4_LITE
            const bool multi_write = dec_batch && !g_no_multi_gr && n > 1;
            const bool ple_window = ple_batch_kv && multi_write && hist_snap_ && cs->is_in_order() && !batch_rec_ && tb == 0 && n == T && n <= 8 &&
                HC == 4 && N == 2048 && HS == kernels::ple_window::history && !std::getenv("STRATA_MMVF_ROWS") &&
                qwen4_bmg::dense_gdn() && qwen4_ple_window_supported(cs) && strata::kqp_b70::enabled(cs->get_device());
#endif
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
#ifdef STRATA_Q4_LITE
            if (ple_window) {
                kernels::ple_window::project_rows(*cs, n, ple_, ss.ple.w, xn_, z_);
            } else if (ple_batch_kv) {
#else
            if (ple_batch_kv) {
#endif
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
#ifndef STRATA_Q4_LITE
            const bool multi_write = dec_batch && !g_no_multi_gr && n > 1;
#endif
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
#ifdef STRATA_Q4_LITE
            if (ple_window) {
                kernels::ple_window::apply(*cs, n, xn_, z_, R_, ss.ple.hist, hist_snap_,
                                           nullptr, ss.ple.w);
            } else for (int t = tb; t < te; ++t) {
#else
            for (int t = tb; t < te; ++t) {
#endif
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
            }
        }
        const bool qwen4_hc_quantize = qwen4_bmg::hc();
        const bool fused_hc_quantize = qwen4_hc_quantize && strata::qwen4_bmg::verify(cs->get_device());
#ifdef STRATA_Q4_LITE
        HcGdnOutput gdn_input{};
#endif
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            strata::workload_trace::Scope gr_trace("decode.gr_read", cs, n, HC * N, g.hc_lr, HC, N, half);
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (fused_hc_quantize || qcnt_ != nullptr || (b60_gr_q8_requested() && n==1)) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
            if (default_gr() && (ar_on() || partial) && !batch_rec_ && !ep_on() && !prof_on_ && !g_stepped && !qcnt_ &&
#else
            if (default_gr() && ar_on() && !batch_rec_ && !ep_on() && !prof_on_ && !g_stepped && !qcnt_ &&
#endif
                lb_ == 0 && le_ == g.n_layers && xq_ && nat_xq_ && strata::kernels::cpu::expert_layout().sk) {
                auto first = fa[0];
                first.q8_mixed = half == 0 ? xq_ : nat_xq_ + size_t(tb) * (N / 32) * 36;
                const auto* packed = q4s_hc_ ? q4s_hc_ + (2 * l + half) * q4s_hc::bank_bytes : nullptr;
                if (q4s_hc::read(first, n, xn_ + size_t(tb) * HC * N, cs, packed, q4s_hc_mixed_)) {
                    static std::once_flag announced;
                    std::call_once(announced, [] { std::fprintf(stderr, "strata verify: Q4S HC fused Q8_1 active\n"); });
                    return true;
                }
            }
#endif
#ifdef STRATA_Q4_LITE
            const size_t up_stride = qwen4_hc_columns_ ? qwen4_bmg::hc_up_column_bytes :
                qwen4_hc_up_q6_ ? qwen4_bmg::hc_up_elements : qwen4_bmg::hc_up_packed_bytes;
            const uint8_t* packed_up = qwen4_hc_up_ ? qwen4_hc_up_ + (2 * l + half) * up_stride : nullptr;
#else
            const uint8_t* packed_up = qwen4_hc_up_ ?
                qwen4_hc_up_ + (2 * l + half) * (qwen4_hc_up_q6_ ? strata::qwen4_bmg::hc_up_elements
                                                                 : strata::qwen4_bmg::hc_up_packed_bytes) : nullptr;
#endif
            const uint8_t* packed_down = qwen4_hc_down_ ?
                qwen4_hc_down_ + (2 * l + half) * (qwen4_hc_down_q8_ ? strata::qwen4_bmg::hc_down_inject_q8_bytes
                                                                     : strata::qwen4_bmg::hc_down_inject_packed_bytes) : nullptr;
#ifdef STRATA_Q4_LITE
            HcUpLayout layout = HcUpLayout::Default;
            if (qwen4_hc_up_q6_)
                layout = qwen4_hc_columns_ ? HcUpLayout::Q6Columns : HcUpLayout::Q6Rows;
            const uint8_t* next_weights = nullptr;
            if (qwen4_hc_columns_ && qwen4_hc_down_q8_ && !prof_on_ && !batch_rec_ &&
                tb == 0 && n == T && n >= 1 && n <= 8 && N == 2048) {
                if (half == 0 && !is_qsa_layer(g, l) && fa[0].q8_mixed == xq_) {
                    const auto* input = v.get("attn_qkv.weight");
                    const auto* gate = v.get("attn_gate.weight");
                    if (input && gate && input->native_type == 13 && gate->native_type == 13) {
                        gdn_input.buffer = qwen4_gdn_q5_buffer(xq_, y_dummy_, size_t(n) * ZV * sizeof(float), N, C, ZV, n, cs);
                        if (gdn_input.buffer && input->ne0 == N && input->ne1 == C)
                            next_weights = static_cast<const uint8_t*>(input->native_data);
                    }
                } else if (half == 1 && NE == 256) {
                    const auto* router = v.get("ffn_gate_inp.weight");
                    if (router && router->ne0 == N && router->ne1 == NE)
                        next_weights = static_cast<const uint8_t*>(router->data);
                } else if (half == 0 && is_qsa_layer(g, l) && ID == 128 && IQ == 4) {
                    const auto* query = v.get("indexer.q_proj.weight");
                    if (query && query->ne0 == N && query->ne1 == ID * IQ)
                        next_weights = static_cast<const uint8_t*>(query->data);
                }
            }
#endif
            return fused_gr_read_multi_packed(fa, n, xn_ + (size_t) tb * HC * N, cs,
                (prof_on_ && grp == 0) ? prof_ : nullptr, (int) (l * kProfPer + (half == 0 ? 27 : 30)),
#ifdef STRATA_Q4_LITE
                packed_up, packed_down, layout, qwen4_hc_down_q8_, half == 0 ? &gdn_input : nullptr, next_weights,
                half == 0 && routed.partials ? &routed : nullptr);
#else
                packed_up, packed_down, qwen4_hc_up_q6_, qwen4_hc_down_q8_);
#endif
        };
#ifdef STRATA_Q4_LITE
        auto output_codes = [&](const WeightRef* w, int64_t input) -> const uint8_t* {
            if (prof_on_ || batch_rec_ || tb != 0 || n != T || n < 1 || n > 8 ||
                N != 2048 || input != 4096 || w->native_type != 8 || !w->native_data ||
                reinterpret_cast<uintptr_t>(xq_) % 64 || !b60_mtp_q8_cache_requested() ||
                !qwen4_bmg::resident() || !strata::kqp_b70::enabled(cs->get_device())) return nullptr;
            size_t offset = 0;
            const auto* panel = b60_cached_mtp_q8_weight(w->native_data, int(N), int(input), n,
                                                        int(dpct::get_device_id(cs->get_device())), &offset);
            if (offset != qwen4_output::code_bytes || reinterpret_cast<uintptr_t>(panel) % alignof(uint32_t)) return nullptr;
            return static_cast<const uint8_t*>(panel);
        };

        auto project_output = [&](const WeightRef* w, int input) {
#ifdef STRATA_Q4S_BMG_AOT
            if (!strata::kernels::lora().covers(strata::kernels::LoraTarget::kMixerOut, l) && fused_hc_quantize && HC == 4 && qwen4_hc_columns_ && qwen4_hc_down_q8_) {
                if (const auto* panel = output_codes(w, input)) {
                    const auto* norm = static_cast<const float*>(wn[1]->data);
                    if (norm && !(reinterpret_cast<uintptr_t>(norm) % alignof(uint64_t))) {
                        qwen4_project_to_hc(panel, xq_, bo_, n, {Rt(0), norm, inj_}, cs);
                        return;
                    }
                }
            }
#endif
            native_mmvq(w->native_type, w->native_data, xq_, bo_ + tb * N, input, int(N), n, cs);
        };

#endif
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        if (tap_on_ && tap_block_ && !batch_rec_ && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
        }
        stamp(l, 1, grp);
#ifdef STRATA_Q4_LITE
        routed = {};
#endif
        float* xm = mixed_ + tb * N;
#if defined(STRATA_Q4S_BMG_AOT)
        auto pair_q8 = [&](const WeightRef* a, const WeightRef* b, float* ya, float* yb,
                           int rows_a, int rows_b) {
            return !batch_rec_ && g_lfuse_pair() && a->native_type == 8 && b->native_type == 8 &&
                   strata::kernels::cpu::expert_layout().sk &&
                   q4s_q8_pair(a->native_data, b->native_data, xq_, ya, yb, int(N), rows_a, rows_b, n, cs);
        };
#endif
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                if (!q8_attn) native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                bool paired = false;
#if defined(STRATA_Q4S_BMG_AOT)
                paired = pair_q8(wqkv, wg, qkv + size_t(tb) * C, z_ + size_t(tb) * ZV, int(C), int(ZV));
#endif
                if (!paired && !prof_on_ && wqkv->native_type == wg->native_type &&
                    !(wqkv->native_type == 8 && (strata::kernels::b60_has_mtp_q8_cache(wqkv->native_data) ||
                                                 strata::kernels::b60_has_mtp_q8_cache(wg->native_data))) &&
                    qwen4_xe2_w3_gemm_jobs_enabled(cs)) {
                    const Qwen4W3GemmJob gdn_jobs[2] = {
                        {static_cast<const uint8_t*>(wqkv->native_data), qkv + (size_t) tb * C, (int) C},
                        {static_cast<const uint8_t*>(wg->native_data), z_ + (size_t) tb * ZV, (int) ZV},
                    };
                    paired = qwen4_xe2_w3_try_gemm_jobs(wqkv->native_type, gdn_jobs, 2, xm, n, (int) N, cs);
                }
                const bool lora_ab_l = strata::kernels::lora().covers(strata::kernels::LoraTarget::kGdnAlpha, l) ||
                                       strata::kernels::lora().covers(strata::kernels::LoraTarget::kGdnBeta, l);
                // The dummy GDN output is idle during these two projections.
                float* gdn_scratch = y_dummy_ + size_t(tb) * ZV;
                const bool prepared_q5 = !paired && wqkv->native_type == 13 && wg->native_type == 13 &&
#ifdef STRATA_Q4_LITE
                    (gdn_input.prepared ||
                     native_qwen4_prepare_gdn_q5(xq_, gdn_scratch, size_t(n) * ZV * sizeof(float), N, C, ZV, n, cs));
#else
                    native_qwen4_prepare_gdn_q5(xq_, gdn_scratch, size_t(n) * ZV * sizeof(float), N, C, ZV, n, cs);
#endif
                // Keep individual timestamps when STRATA_VERIFY_PROFILE is active.
                const bool paired_q5 = prepared_q5 && !prof_on_;
                const bool paired_q8 = !paired && !prof_on_ && wqkv->native_type == 8 && wg->native_type == 8 &&
                    native_qwen4_gdn_q8_pair(wqkv->native_data, wg->native_data, xq_,
                                            qkv + size_t(tb) * C, z_ + size_t(tb) * ZV, n, cs);
#ifdef STRATA_Q4_LITE
                Qwen4GdnAB ab{};
                if (paired_q5) {
                    if (!lora_ab_l && !batch_rec_ && n >= 1 && n <= 8 && HV == 32 &&
                        strata::kqp_b70::enabled(cs->get_device()) && reinterpret_cast<uintptr_t>(xm) % 32 == 0) {
                        ab = {xm, static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                              static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data),
                              gate + size_t(tb) * HV, beta + size_t(tb) * HV};
                    }
#else
                if (paired_q5)
#endif
                    native_qwen4_gdn_q5_pair(wqkv->native_data, wg->native_data, gdn_scratch,
#ifdef STRATA_Q4_LITE
                                            qkv + size_t(tb) * C, z_ + size_t(tb) * ZV, n, cs, ab);
                } else if (prepared_q5)
#else
                                            qkv + size_t(tb) * C, z_ + size_t(tb) * ZV, n, cs);
                else if (prepared_q5)
#endif
                    native_qwen4_gdn_q5_mmvq(wqkv->native_data, gdn_scratch, qkv + size_t(tb) * C, C, n, cs);
                else if (!paired && !paired_q8)
                    native_mmvq(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C, n, cs);
                strata::kernels::lora_apply(strata::kernels::lora().slot(strata::kernels::LoraTarget::kGdnQkv, l), xm, N, n, qkv + (size_t) tb * C, C, cs);
                stamp(l, 2, grp);
                bool z_computed = paired || paired_q5 || paired_q8;
                bool w3_gdn_done = false;
                const bool w3_gdn_ok = !lora_ab_l && !strata::kernels::lora().covers(strata::kernels::LoraTarget::kGdnZ, l);   // it reads z and the gates before --lora adds to them
#ifdef STRATA_Q4_LITE
                if (w3_gdn_ok && !batch_rec_ && tb == 0 && !prof_on_ && !gdn_history_ && !gdn_single_ && !wave2_gdn &&
                    qwen4_xe2_w3_gdn_decode_enabled(cs)) {
#else
                if (w3_gdn_ok && !batch_rec_ && tb == 0 && !prof_on_ && qwen4_xe2_w3_gdn_decode_enabled(cs)) {
#endif
                    if (!z_computed) {
                        if (prepared_q5)
                            native_qwen4_gdn_q5_mmvq(wg->native_data, gdn_scratch, z_ + size_t(tb) * ZV, ZV, n, cs);
                        else
                            native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, cs);
                        z_computed = true;
                    }
                    w3_gdn_done = qwen4_xe2_w3_try_gdn_decode(
                        (int) (gi - ss.gdn_ord0), n, (int) N, (int) HK, (int) HV, (int) g.ssm_state_size,
                        xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                        qkv + (size_t) tb * C, z_ + (size_t) tb * ZV, EPS, self_commit,
                        y_ + (size_t) tb * ZV, (void*) xq_, cs);
                }
                bool quantized_gdn_output = w3_gdn_done;
                if (!w3_gdn_done) {
#ifdef STRATA_Q4_LITE
                Qwen4GdnConv local_conv{};
#endif
                if (batch_rec_ && b70_indirect_batch_) {
                    const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
                    const int64_t gdn_off = (gi - ss.gdn_ord0) * (int64_t) gdn_floats;
                    const int64_t conv_off = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_l2_batch_indirect(slot_gdn_d_, gdn_off, conv_off, meta, n,
                                               qkv + (size_t) tb * C, (const float*) wc->data,
                                               hb + (size_t) tb * C, (int) C, (int) (2 * HK), EPS,
                                               b70_batch_self_commit_, cs);
                } else if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0);
                    }
#ifdef STRATA_Q4_LITE
                } else if (gdn_history_ && !self_commit && tb == 0 && te == n && n > 1) {
                    // The deferred path commits the raw QKV prefix after
                    // verification. No later kernel needs the normalized rows.
                    local_conv = {conv, qkv, static_cast<const float*>(wc->data)};
#endif
                } else {
                    // A one-token window advances its convolution history and state.
                    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                      self_commit);
                }
                stamp(l, 3, grp);
                if (lora_ab_l) {
                    for (int t0 = 0; t0 < n; t0 += 8) {
                        const int nt = std::min(8, n - t0);
                        bf16_gemv_fp32_mmvf_multi(xm + (size_t) t0 * N, N, (const uint16_t*) wa->data,
                                                  ab_alpha_ + (size_t) (tb + t0) * HV, HV, N, HV, nt, cs);
                        bf16_gemv_fp32_mmvf_multi(xm + (size_t) t0 * N, N, (const uint16_t*) wb->data,
                                                  ab_beta_ + (size_t) (tb + t0) * HV, HV, N, HV, nt, cs);
                    }
                    const strata::kernels::LoraGroupItem ab_items[2] = {
                        {strata::kernels::lora().slot(strata::kernels::LoraTarget::kGdnAlpha, l), ab_alpha_ + (size_t) tb * HV, HV},
                        {strata::kernels::lora().slot(strata::kernels::LoraTarget::kGdnBeta, l), ab_beta_ + (size_t) tb * HV, HV},
                    };
                    strata::kernels::lora_apply_group(ab_items, 2, xm, N, n, cs);
                    gdn_ab_epilogue(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                    (const float*) wdt->data, (const float*) wsa->data,
                                    gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) HV, n, cs);
                } else
#ifdef STRATA_Q4_LITE
                if (!ab.input)
#endif
                {
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, cs);
                }
                stamp(l, 4, grp);
                if (!z_computed) {
                    if (prepared_q5)
                        native_qwen4_gdn_q5_mmvq(wg->native_data, gdn_scratch, z_ + size_t(tb) * ZV, ZV, n, cs);
                    else
                        native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, cs);
                }
                strata::kernels::lora_apply(strata::kernels::lora().slot(strata::kernels::LoraTarget::kGdnZ, l), xm, N, n, z_ + (size_t) tb * ZV, ZV, cs);
                stamp(l, 5, grp);
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                static const bool gdn_groups_on = [] {   // STRATA_BATCH_GDN_GROUPS=1, all slots in one launch
                    const char* e = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return e != nullptr && std::atoi(e) != 0;
                }();
                const bool use_gdn_groups = gdn_groups_on ||
                                            strata::kqp_b70::subfeature(cs->get_device(), "STRATA_BATCH_GDN_GROUPS");
                if (batch_rec_ && b70_indirect_batch_) {
                    const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
                    const int64_t gdn_off = (gi - ss.gdn_ord0) * (int64_t) gdn_floats;
                    gdn_step_norm_batch_indirect(slot_gdn_d_, gdn_off, meta, n, hb + (size_t) tb * C, (int) C,
                                                 gate + (size_t) tb * HV, beta + (size_t) tb * HV,
                                                 z_ + (size_t) tb * ZV, (const float*) wnm->data, EPS,
                                                 y_ + (size_t) tb * ZV, (int) HK, (int) HV,
                                                 b70_batch_self_commit_, false, nullptr, 0, cs);
                } else if (batch_rec_ && use_gdn_groups && te - tb <= kGdnGroupsMax) {
                    GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                    }
                    gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                         (int) HV, false, cs);
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, nullptr, cs, 0);
                    }
                } else {
                    const bool qwen4_gdn_q8 =
                        (qwen4_bmg::dense_gdn() || qwen4_bmg::a770_gdn16(cs->get_device())) && !g_qfuse();
#ifdef STRATA_Q4_LITE
                    const auto* codes = wave2_gdn && (n >= 2 || self_commit) ? output_codes(wout, ZV) : nullptr;
                    const bool fuse = !wave2_gdn || codes;
                    const bool prepared = qwen4_gdn_q8 && (!self_commit || codes) && tb == 0 &&
                        gdn_try_qwen4_norm(state, hb, int(C), gate, beta, z_, (const float*) wnm->data,
                                           EPS, y_, int(HK), int(HV), te, cs, fuse ? xq_ : nullptr,
                                           codes, wave2_gdn, self_commit,
                                           gdn_history_ ? gdn_history_ + gi * HV : nullptr, tok_ + T,
                                           gdn_single_ && T == 1, local_conv);
                    if ((gdn_history_ || (gdn_single_ && T == 1)) && !prepared) {
                        if (gdn_rejected) *gdn_rejected = true;
                        err = "verify: tiled GDN reader lost its output panel";
                        return false;
                    }
                    quantized_gdn_output = prepared && fuse;
                    if (!prepared)
#else
#ifdef STRATA_Q4_LITE
                    if (qwen4_gdn_q8 && !self_commit && !wave2_gdn && tb == 0)
#else
                    if (qwen4_gdn_q8 && !self_commit && tb == 0)
#endif
                        quantized_gdn_output = gdn_try_qwen4_readonly_norm(
                            state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                            y_, (int) HK, (int) HV, te, cs, xq_);
                    if (!quantized_gdn_output)
#endif
                        gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                            (int) HK, (int) HV, te, self_commit ? one_ : nullptr, cs, tb,
                                            g_qfuse() ? (void*) xq_ : nullptr);
                }
#ifdef STRATA_Q4_LITE
                }
                stamp(l, 6, grp);
                if (!quantized_gdn_output && !g_qfuse()) {
                    const float* residual = y_ + size_t(tb) * ZV;
                    if (!wave2_gdn || !b70_esimd_quantize_q8_1(residual, xq_, int(ZV) * n, cs))
                        native_quantize_q8_1(residual, xq_, int(ZV), n, cs);
#else
                }
                stamp(l, 6, grp);
                if (!quantized_gdn_output && !g_qfuse()) {
#ifdef STRATA_Q4_LITE
                    const float* residual = y_ + size_t(tb) * ZV;
                    if (!wave2_gdn || !b70_esimd_quantize_q8_1(residual, xq_, int(ZV) * n, cs))
                        native_quantize_q8_1(residual, xq_, int(ZV), n, cs);
#else
                    native_quantize_q8_1(y_ + (size_t) tb * ZV, xq_, (int) ZV, n, cs);
#endif
#endif
                }
#ifdef STRATA_Q4_LITE
                project_output(wout, int(ZV));
#else
                native_mmvq(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n, cs);
#endif
                strata::kernels::lora_apply(l, y_ + (size_t) tb * ZV, ZV, n, bo_ + tb * N, N, cs);
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, cs);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, cs);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
#ifdef STRATA_Q4_LITE
                bool gated = false;
                // A one-row resident window can issue the same independent Q/K/V and
                // index projections, including the linear append at its single position.
                const bool one_qsa = n == 1 && T == 1 && G == 1 && !prof_on_ && !batch_rec_ &&
                    qwen4_bmg::qsa() && qwen4_bmg::resident() && strata::kqp_b70::enabled(cs->get_device()) &&
                    qwen4_bmg::verify(cs->get_device()) && N == 2048 && NH == 16 && NKV == 2 && HD == 256 &&
                    st.kv_int8 && !st.kv_hybrid && !st.kv_rot;
                const bool qb = dec_batch && (n > 1 || one_qsa) && native_qsa_enabled() && native_rope_enabled() && !st.kv_q4;
#else
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && !st.kv_q4;
#endif
                if (!q8_attn) native_quantize_q8_1(xm, xq_, (int) N, n, cs);
#ifdef STRATA_Q4_LITE
                auto* k_rows = kcur_ + tb * NKV * HD;
                auto* v_rows = vcur_ + tb * NKV * HD;
                const bool pair_index = qb && !prof_on_ && !batch_rec_ && N == 2048 && ID == 128 && IQ == 4 &&
                    strata::kqp_b70::enabled(cs->get_device());
                Qwen4IndexPair index{xm, static_cast<const uint16_t*>(wik->data), static_cast<const uint16_t*>(wiq->data),
                                     idx_raw + tb * ID, qidx_ + tb * IQ * ID};
                bool kv_paired = false, qkv_ready = false, paired_index = false;
#if defined(STRATA_Q4S_BMG_AOT)
                if (qb && !prof_on_ && !batch_rec_ && N == 2048 && NH == 16 && NKV == 2 && HD == 256 &&
                    wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                    auto project = [&](const Qwen4IndexPair* pair) {
                        return qwen4_q8_qkv(wq->native_data, wk->native_data, wv->native_data, xq_,
                                            qfull_ + tb * NH * 2 * HD, k_rows, v_rows, n, cs, pair);
                    };
                    paired_index = pair_index && project(&index);
                    qkv_ready = paired_index || project(nullptr);
                }
#endif
                if (pair_index && !paired_index)
                    paired_index = qwen4_indexer_pair(xm, index.key, index.query, index.k, index.q, n, cs);
                if (qb) {
                    if (!paired_index)
                        bf16_gemv_fp32_mmvf_multi(xm, N, static_cast<const uint16_t*>(wik->data),
                                                  idx_raw + tb * ID, ID, N, ID, n, cs);
                } else for (int t = tb; t < te; ++t)
#else
                if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, cs);
                else for (int t = tb; t < te; ++t)
#endif
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
#ifndef STRATA_Q4_LITE
                auto* k_rows = kcur_ + tb * NKV * HD;
                auto* v_rows = vcur_ + tb * NKV * HD;
                bool kv_paired = false;
#endif
#if defined(STRATA_Q4S_BMG_AOT)
#ifdef STRATA_Q4_LITE
                kv_paired = qkv_ready || pair_q8(wk, wv, k_rows, v_rows, int(NKV * HD), int(NKV * HD));
#else
                kv_paired = pair_q8(wk, wv, k_rows, v_rows, int(NKV * HD), int(NKV * HD));
#endif
#endif
                if (!kv_paired && !prof_on_ && wk->native_type == wv->native_type &&
                    !(wk->native_type == 8 && (strata::kernels::b60_has_mtp_q8_cache(wk->native_data) ||
                                               strata::kernels::b60_has_mtp_q8_cache(wv->native_data))) &&
                    qwen4_xe2_w3_gemm_jobs_enabled(cs)) {
                    const Qwen4W3GemmJob kv_jobs[2] = {
                        {static_cast<const uint8_t*>(wk->native_data), k_rows, (int) (NKV * HD)},
                        {static_cast<const uint8_t*>(wv->native_data), v_rows, (int) (NKV * HD)},
                    };
                    kv_paired = qwen4_xe2_w3_try_gemm_jobs(wk->native_type, kv_jobs, 2, xm, n, (int) N, cs);
                }
                if (!kv_paired && !(qwen4_bmg::qsa() && wk->native_type == 8 && wv->native_type == 8 &&
                      native_q8_0_packed_pair(wk->native_data, wv->native_data, xq_, k_rows, v_rows,
                                              (int)N, (int)(NKV * HD), n, cs))) {
                    native_mmvq(wk->native_type, wk->native_data, xq_, k_rows, (int)N, (int)(NKV * HD), n, cs);
                    native_mmvq(wv->native_type, wv->native_data, xq_, v_rows, (int)N, (int)(NKV * HD), n, cs);
                }
                strata::kernels::lora_apply(strata::kernels::lora().slot(strata::kernels::LoraTarget::kAttnK, l), xm, N, n, kcur_ + tb * NKV * HD, NKV * HD, cs);
                strata::kernels::lora_apply(strata::kernels::lora().slot(strata::kernels::LoraTarget::kAttnV, l), xm, N, n, vcur_ + tb * NKV * HD, NKV * HD, cs);
#ifdef STRATA_Q4_LITE
                // The first group has consecutive positions from stage_inputs. Append up to
                // two index blocks in parallel with Q/K norm, RoPE, KV writes and rollback snapshot.
                const bool prepared = !strata::kernels::lora().covers(strata::kernels::LoraTarget::kAttnQ, l) && qkv_ready && paired_index && fuse_nr && n == T && n <= 8 &&
                    tb == 0 && G == 1 && !ep_on() && !g_no_batch_kv &&
                    s.idx_block == 4 && s.page_size == 4 && s.n_rot == 64 && !st.kv_rot && !st.kv_hybrid &&
                    st.kv_mode == 0 && st.kv_int8 && !st.host.present() && st.page_table && st.k_q && st.v_q &&
                    st.k_scale && st.v_scale && st.idx_tail && st.idx_dead && st.idx_pooled && st.idx_block_pos &&
                    st.max_cells > 0 && st.max_cells <= INT32_MAX;
                if (prepared) {
                    const kernels::qwen4_stage::Rows input{
                        qfull_, kcur_, vcur_, qcur_, qidx_,
                        static_cast<const float*>(wqn->data), static_cast<const float*>(wkn->data),
                        static_cast<const float*>(wiqn->data), pos_, pos_k, pos_i,
                        step_ + kStepPos, kStepCount,
                        st.page_table, st.k_q, st.v_q, st.k_scale, st.v_scale, st.idx_tail, tail_snap_ + size_t(qi) * TS};
                    const kernels::qwen4_stage::Linear linear{idx_raw, static_cast<const float*>(wikn->data),
                        st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, int(st.max_cells)};
                    kernels::qwen4_stage::prepare(cs, n, input, rope_scaling(), EPS, linear);
                } else if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
#else
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
#endif
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (batch_rec_ && b70_indirect_batch_) {
                    if (!b70_batch_self_commit_) {
                        const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
                        qsa_tail_copy_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qi, (int) nQall,
                                                     meta, n, tail_snap_b_, TS, false, cs);
                    }
                } else if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                    for (int t = tb; t < te; ++t)
                        if (t == tb || brow_[t] != brow_[t - 1])
                            copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                             slot_ss(t).qsa_states[qi].idx_tail, TS, cs);
#ifdef STRATA_Q4_LITE
                } else if (!prepared && grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
#else
                } else
                if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
#endif
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token
                if (batch_rec_ && b70_indirect_batch_ && !g_no_batch_kv) {
                    kv_append_q8_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qi, (int) nQall,
                                                d_brow_ + tb, n, step_ + tb * kStepCount, kStepCount,
                                                kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD,
                                                (int) (NKV * HD), s, cs);
#ifdef STRATA_Q4_LITE
                } else if (!prepared && dec_batch && !g_no_batch_kv && !batch_rec_) {
#else
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
#endif
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
#ifdef STRATA_Q4_LITE
                } else if (!prepared) for (int t = tb; t < te; ++t) {
#else
                } else
                for (int t = tb; t < te; ++t) {
#endif
                    const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                if (batch_rec_ && b70_indirect_batch_ && !g_no_batch_kv) {
                    const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
                    qsa_indexer_append_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qi, (int) nQall,
                                                      meta, n, idx_raw + tb * ID, step_ + tb * kStepCount, kStepCount,
                                                      nullptr, 0, false, (const float*) wikn->data, EPS, s,
                                                      rope_scaling(), cs);
#ifdef STRATA_Q4_LITE
                } else if (!prepared && dec_batch && !g_no_batch_kv && !batch_rec_) {
#else
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
#endif
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                    n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                    rope_scaling(), cs);
#ifdef STRATA_Q4_LITE
                } else if (!prepared) {
#else
                } else {
#endif
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                        native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                  (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                  rope_scaling(), cs);
                    }
                }
                stamp(l, 9, grp);
#ifdef STRATA_Q4_LITE
                if (!qkv_ready)
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, cs);
#else
                native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD),
                            n, cs);
#endif
                strata::kernels::lora_apply(strata::kernels::lora().slot(strata::kernels::LoraTarget::kAttnQ, l), xm, N, n, qfull_ + tb * NH * 2 * HD, NH * 2 * HD, cs);
                const bool w3_kvpack_q =
#ifdef STRATA_Q4_LITE
                    !prepared && !prof_on_ && qwen4_xe2_w3_kvpack_enabled(cs) &&
#else
                    !prof_on_ && qwen4_xe2_w3_kvpack_enabled(cs) &&
#endif
                    rope_scaling().type == RopeScalingType::None &&
                    qwen4_xe2_w3_try_kvpack_q(qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD), (int) (2 * HD),
                                              (const float*) wqn->data, qcur_ + tb * NH * HD, n, (int) NH, (int) HD,
                                              (int) s.n_rot, EPS, tok_pos_ + tb, cs);
#ifdef STRATA_Q4_LITE
                if (qb && !prepared) {
#else
                if (qb) {
#endif
                    if (!w3_kvpack_q) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, cs);
                        } else {
                        /*
                        DPCT1124: cudaMemcpy2DAsync is migrated to asynchronous
                        memcpy API. While the origin API might be synchronous, it
                        depends on the type of operand memory, so you may need to
                        call wait() on event return by memcpy API to ensure
                        synchronization behavior.
                        */
                        if (DPCT_CHECK_ERROR(dpct::async_dpct_memcpy(
                                qcur_ + tb * NH * HD, (size_t)HD * 4,
                                qfull_ + tb * NH * 2 * HD, (size_t)HD * 2 * 4,
                                (size_t)HD * 4, (size_t)(n * NH),
                                dpct::device_to_device, *cs)) != 0) {
                            err = "verify: the q/gate split failed";
                            return false;
                        }
                        norm_rope(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH);
                        }
                    }
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);   // <Hq, Hk> = <q, k>
#ifdef STRATA_Q4_LITE
                    if (!paired_index)
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
#else
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
#endif
                                              N, IQ * ID, n, cs);
                    norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
#ifdef STRATA_Q4_LITE
                } else if (!prepared) {
#else
                } else {
#endif
                if (!w3_kvpack_q) {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (fuse_nr) {
                        native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                 (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, cs);
                    } else {
                    /*
                    DPCT1124: cudaMemcpy2DAsync is migrated to asynchronous
                    memcpy API. While the origin API might be synchronous, it
                    depends on the type of operand memory, so you may need to
                    call wait() on event return by memcpy API to ensure
                    synchronization behavior.
                    */
                    if (DPCT_CHECK_ERROR(dpct::async_dpct_memcpy(
                            qc, (size_t)HD * 4, qfull_ + t * NH * 2 * HD,
                            (size_t)HD * 2 * 4, (size_t)HD * 4, (size_t)NH,
                            dpct::device_to_device, *cs)) != 0) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    }
                }
                }
                if (st.kv_rot) {
                    for (int t = tb; t < te; ++t)
                        fwht256_inplace_cuda(qcur_ + t * NH * HD, NH, cs);   // <Hq, Hk> = <q, k>
                }
                for (int t = tb; t < te; ++t) {
                    float* qx = qidx_ + t * IQ * ID;
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                }
                }
                stamp(l, 10, grp);
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step (scores with each row's own indexer
                // keys, the top-k over all rows, attention with each row's own pools): the same per-row arithmetic.
                // Not with KV streaming (qsa_kv_resolve has work per slot then).
                static const bool attn_rows = [] {
                    const char* e = std::getenv("STRATA_BATCH_ATTN_ROWS");
                    return e != nullptr && std::atoi(e) != 0;
                }();
                if (batch_rec_ && b70_indirect_batch_) {
                    qsa_block_scores_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qi, (int) nQall,
                                                    d_brow_ + tb, n, qidx_ + tb * IQ * ID,
                                                    step_ + tb * kStepCount, max_blocks_, s,
                                                    scores_ + (size_t) tb * max_blocks_, cs);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_,
                                   s, sel_ + (size_t) tb * cap_, cs);
                    qsa_decode_attn_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qi, (int) nQall,
                                                   d_brow_ + tb, n, qcur_ + tb * NH * HD,
                                                   sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                   attn_ + tb * NH * HD, cs);
                } else {
                const bool use_attn_rows = attn_rows ||
                                           strata::kqp_b70::subfeature(cs->get_device(), "STRATA_BATCH_ATTN_ROWS");
                bool rows_ok = batch_rec_ && use_attn_rows && te - tb <= kAttnRowsMax;
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                if (rows_ok) {
                    const int n_rows = te - tb;
                    QsaScoreRows sr;
                    QsaAttnPoolsRows pr;
                    sr.n = pr.n = n_rows;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        sr.pooled[t - tb] = sx.idx_pooled;
                        sr.dead[t - tb] = sx.idx_dead;
                        pr.p[t - tb] = qsa_attn_pools(sx);
                    }
                    qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                          scores_ + (size_t) tb * max_blocks_, cs);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows, max_blocks_, cap_,
                                   s, sel_ + (size_t) tb * cap_, cs);
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                } else if (g_batch_qsa_attn && batch_rec_ && [&] {
                               for (int t = tb; t < te; ++t)
                                   if (slot_ss(t).qsa_states[qi].kv_mode == 1) return false;
                               return true;
                           }()) {
                    QsaAttnPools px[kVerifyMaxT];
                    int rows[kVerifyMaxT], ng = 0;
                    for (int t = tb; t < te;) {   // a slot's rows are contiguous
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID,
                                         step_ + first * kStepCount, t - first, max_blocks_, s,
                                         scores_ + (size_t) first * max_blocks_, cs);
                        px[ng] = qsa_attn_pools(sx);
                        rows[ng++] = t - first;
                    }
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                   cap_, s, sel_ + (size_t) tb * cap_, cs);
                    qsa_decode_attn_multi(qcur_ + tb * NH * HD, px, rows, ng, sel_ + (size_t) tb * cap_,
                                          step_ + tb * kStepCount, cap_, s,
                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, cs);
                } else
                if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                         max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_ + t * kStepCount, 1, max_blocks_, cap_, s,
                                       sel_ + (size_t) t * cap_, cs);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_ + t * kStepCount, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_, step_ + t * kStepCount,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                    }
                } else {
                    auto* query = qidx_ + tb * IQ * ID;
                    auto* steps = step_ + tb * kStepCount;
                    auto* scores = scores_ + size_t(tb) * max_blocks_;
                    auto* ids = sel_ + size_t(tb) * cap_;
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
                    const bool native = (ar_on() || partial) && !ep_on() && !batch_rec_ && lb_ == 0 && le_ == g.n_layers;
#else
                    const bool native = ar_on() && !ep_on() && !batch_rec_ && lb_ == 0 && le_ == g.n_layers;
#endif
                    if (!native || !q4s_block_scores(st.idx_pooled, st.idx_dead, query, steps, n, max_blocks_, s, scores, cs, 0))
#endif
                        qsa_block_scores(st.idx_pooled, st.idx_dead, query, steps, n, max_blocks_, s, scores, cs);
#ifdef STRATA_Q4S_BMG_AOT
                    if (!native || !q4s_block_topk(scores, steps, n, max_blocks_, cap_, s, ids, cs, 0))
#endif
                        qsa_block_topk(scores, steps, n, max_blocks_, cap_, s, ids, cs);
                    stamp(l, 11, grp);
                    const QsaAttnPools pools = qsa_attn_pools(st);
                    const int kv_chunk = st.kv_mode == 1
                        ? std::min(n, strata::kernels::kv_stream_max_rows_per_chunk(st.map.n_slots, cap_, s.page_size))
                        : n;
                    for (int off = 0; off < n; off += kv_chunk) {
                        const int cn = std::min(kv_chunk, n - off);
                        const int row0 = tb + off;
                        auto* c_ids = sel_ + size_t(row0) * cap_;
                        auto* c_steps = step_ + row0 * kStepCount;
                        // Resolve selected keys inside the captured graph before either INT8 reader, chunked to fit st.map.n_slots (A3).
                        qsa_kv_resolve(st, *g_, c_ids, c_steps, cn, cap_, cs);
                        if (off == 0) stamp(l, 12, grp);
                        auto* c_scratch = attn_scratch_ + size_t(row0) * attn_scratch_floats_;
                        auto* c_q = qcur_ + row0 * NH * HD;
                        auto* c_output = attn_ + row0 * NH * HD;
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4S_BMG_AOT) && defined(STRATA_XMX_SG16)
                        // Fully resident GGUF sessions also qualify for the generic
                        // Q4S vector kernel. Produce the gated image before that
                        // dispatch only if no further KV rotation or chunked KV streaming is required.
                        if (kv_chunk == n && off == 0 && native && qb && !prof_on_ && !st.kv_rot && !st.kv_hybrid && qwen4_bmg::qsa())
                            gated = qwen4_qsa_gated(c_q, pools, c_ids, c_steps, cap_, s, c_scratch,
                                                    qfull_ + tb * NH * 2 * HD, xq_, cn, cs, output_codes(wo, NH * HD));
#endif
                        if (!gated) {
#endif
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
                            if (native && q4s_attention_int8(c_q, pools, c_ids, c_steps, cap_, s, c_scratch, c_output, cn, cs)) {
                                static std::once_flag announced;
                                std::call_once(announced, [] { std::fprintf(stderr, "strata verify: Q4S vector INT8 attention active\n"); });
                            } else
#else
                        if (native && q4s_attention_int8(c_q, pools, c_ids, c_steps, cap_, s, c_scratch, c_output, cn, cs)) {
                            static std::once_flag announced;
                            std::call_once(announced, [] { std::fprintf(stderr, "strata verify: Q4S vector INT8 attention active\n"); });
                        } else
#endif
#endif
#ifdef STRATA_Q4_LITE
                                qsa_decode_attn_batch(c_q, pools, c_ids, c_steps, cap_, s, c_scratch, c_output, cn, cs);
                        }
#else
                            qsa_decode_attn_batch(c_q, pools, c_ids, c_steps, cap_, s, c_scratch, c_output, cn, cs);
#endif
                    }
                }
                }
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                const bool gate_q8 = qwen4_bmg::qsa();
                if (gate_q8 && (qb || native_qsa_enabled()) && (NH * HD) % 32 == 0 &&
                    qwen4_bmg::verify(cs->get_device())) {
                    static const bool note = [] {
                        if (env_on("STRATA_TRACE")) std::fprintf(stderr, "strata trace: Qwen4 gated QSA output to Q8_1\n");
                        return true;
                    }();
                    (void) note;
#ifdef STRATA_Q4_LITE
                    if (!gated)
                        native_qsa_gate_quantize_q8_1(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD,
                                                       xq_, int(NH), int(HD), n, cs);
#else
                    native_qsa_gate_quantize_q8_1(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD,
                                                 xq_, int(NH), int(HD), n, cs);
#endif
                    stamp(l, 14, grp);
                } else {
                    if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                  (int) (n * NH), (int) HD, cs);
                    else
                    for (int t = tb; t < te; ++t) {
                        if (native_qsa_enabled())
                            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                  (int) NH, (int) HD, cs);
                        else
                            qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                    }
                    stamp(l, 14, grp);
                    native_quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, cs);
                }
#ifdef STRATA_Q4_LITE
                project_output(wo, int(NH * HD));
#else
                native_mmvq(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n, cs);
#endif
                strata::kernels::lora_apply(l, attn32_ + tb * NH * HD, NH * HD, n, bo_ + tb * N, N, cs);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool sh_fork = sh_stream_on() && !merge_down_env && !prof_on_ && !g_stepped &&
                             sh_cs_ != &dpct::get_in_order_queue() &&
                             ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on();
        dpct::queue_ptr sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            dpct::sync_barrier(ev_fork_, cs);
            (sh_cs_)->ext_oneapi_submit_barrier({*ev_fork_});
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = lfuse_on(n) && g_lfuse_gate() ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        const bool w3_moe_on = [&]() {
            if (!ar_on() || ep_on() || batch_rec_ || remote_opt_) return false;
            const auto& lay = strata::kernels::cpu::expert_layout();
            if (!lay.native || (size_t) l >= lay.fmt.size()) return false;
            const auto& f = lay.fmt[(size_t) l];
            if (f.had_gu || f.had_d) return false;
            return qwen4_xe2_w3_layer_ready((int) l, f.gu_type, f.d_type, n, (int) N, (int) g.n_ff, (int) NE, (int) K, cs);
        }();
        const bool w3_skip_old_plan = w3_moe_on && !expert_usage_counts_d_ && g_route_prior() <= 0.0f;
#ifdef STRATA_Q4_LITE
        const bool w4_stream_on = !ar_on() && w4_stream_active_ && !batch_rec_ && !ep_on() && !remote_opt_ &&
                                  !step_hook_ && !always_publish_ && !expert_usage_counts_d_ && g_route_prior() <= 0.0f &&
                                  qwen4_xe2_w4_stream_ready(cs);
#endif
        const bool fuse_route = qwen4_bmg::moe();
        const bool route_planned = !w3_skip_old_plan && fuse_route && (n == 1 || (dec_batch && n <= 8)) && NE == 256 && K == 8 &&
            ar_on() && !ep_on() && w_router && m_plan_err_ && native_router_enabled() &&
            qwen4_bmg::verify(cs->get_device()) && !resident_plan_has_aux(hits_.d_res + l * NE) &&
            !std::getenv("STRATA_RESIDENT_PLAN_COMPACT");
        auto resident_route_plan = [&]() -> Qwen4RoutePlan {
            return {hits_.d_res + l * NE, hits_.cache_base, slot_off_d_, (long long)hits_.blob,
                    plan_ + size_t(grp) * (plan_i32_ + 16), (long long)max_t_ * K, m_plan_err_};
        };
#ifdef STRATA_Q4_LITE
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                        *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
            !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
            return false;
        NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
        // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
        // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
        // native_quantize_q8_1 write the same bytes)
        const bool qdedup_on = g_qdedup(cs) ||
                               strata::kqp_b70::subfeature(cs->get_device(), "STRATA_VERIFY_QDEDUP");
#if defined(STRATA_HAVE_Q4S)
        const bool is_q4s = strata::kernels::cpu::expert_layout().native &&
                            (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                            strata::kernels::cpu::expert_layout().fmt[(size_t) l].gu_type == strata::core::kNativeTypeQ4s;
        qdedup = qdedup_on && !sh_fork && strata::kernels::cpu::expert_layout().native && !is_q4s;
#ifdef STRATA_Q4S_BMG_AOT
        if (is_q4s && q8_ffn && !sh_fork) qdedup = true; // shared expert only; Q4S uses the rotated FP32 rows below
#endif
#else
        qdedup = qdedup_on && !sh_fork && strata::kernels::cpu::expert_layout().native;
#endif
        merged_down[grp] = {};
        const auto& layout = strata::kernels::cpu::expert_layout();
        const bool lora_sh = strata::kernels::lora().covers(strata::kernels::LoraTarget::kShGate, l) ||
                             strata::kernels::lora().covers(strata::kernels::LoraTarget::kShUp, l) ||
                             strata::kernels::lora().covers(strata::kernels::LoraTarget::kShDown, l);
        const bool merge_available = !lora_sh && !w3_moe_on && merge_down_env && ar_on() && !ep_on() && G == 1 && !batch_rec_ && !remote_opt_ && !sh_fork &&
            !b60_layout_requested() && !env_on("STRATA_SYCL_EXPERT_STAGE") && qdedup && layout.native &&
            N == 2048 && K == 8 && g.n_ff == 512 && dec_batch && native_moe_combine_enabled() &&
            shared_expert_native_bf16_enabled() && nsw.gate_type == 8 && nsw.up_type == 8 && nsw.down_type == 8 &&
            [&] {
                const auto& fmt = layout.fmt[size_t(l)];
                return !fmt.had_gu && !fmt.had_d && qwen4_merge_down_supported(
                    native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff), cs);
            }();
        auto project_shared_route = [&] {
            // For a single resident window the HC read can supply both inputs.
            // Keep the separate dispatch for an auxiliary gate override.
            if (route_planned && merge_available && q8_ffn && !w_sgi && !prof_on_ &&
                layout.fmt[size_t(l)].gu_type == 23 && layout.fmt[size_t(l)].d_type == 12) {
                const Qwen4SharedRoute route{static_cast<const uint16_t*>(w_router->data), logits_ + tb * NE,
                                             ids_ + tb * K, w_ + tb * K};
                qwen4_route_shared_prepare(route, resident_route_plan(), xm,
                    nat_xq_ + size_t(tb) * (N / 32) * 36, static_cast<const uint16_t*>(wgi->data),
                    nsw.gate_data, nsw.up_data, nsw.down_data, sh_gate_ + size_t(tb) * g.n_ff,
                    sh_up_ + size_t(tb) * g.n_ff, nsw.q8_1, sh_g_ + tb, n, merged_down[grp], cs);
            }
        };
#endif
#ifdef STRATA_Q4_LITE
        if ((w3_skip_old_plan || w4_stream_on) && w_router != nullptr) {
#else
        if (w3_skip_old_plan && w_router != nullptr) {
#endif
            try {
                if (n == 1) {
                    project_router_logits(xm, ss.moe.x_bf16, static_cast<const uint16_t*>(w_router->data),
                                          logits_ + tb * NE, N, NE, cs);
                } else {
                    if (w_sgi != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready)
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                                  NE, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router w3: " + std::string(e.what()); return false; }
        } else if (route_planned && n == 1) {
#ifdef STRATA_Q4_LITE
            if (native_router_enabled()) project_shared_route();
            if (!merged_down[grp].codes) {
                project_router_logits(xm, ss.moe.x_bf16, static_cast<const uint16_t*>(w_router->data),
                                      logits_ + tb * NE, N, NE, cs);
                native_router_plan_one(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, resident_route_plan(), cs);
            }
#else
            project_router_logits(xm, ss.moe.x_bf16, static_cast<const uint16_t*>(w_router->data),
                                  logits_ + tb * NE, N, NE, cs);
            native_router_plan_one(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, resident_route_plan(), cs);
#endif
        } else if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() &&
            native_router_topk_supported((int) NE, (int) K)) {
            try {   // SYCL port: the fused multi-token router for 256 experts (top-10 / top-8) as well
#ifdef STRATA_Q4_LITE
                project_shared_route();
                if (!merged_down[grp].codes) {
                    if (w_sgi != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready)
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                              NE, n, cs);
                    if (route_planned) {
                        native_router_plan_many(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, resident_route_plan(), cs);
                    } else native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
                }
#else
                if (w_sgi != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                if (route_planned) {
                    native_router_plan_many(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, resident_route_plan(), cs);
                } else native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
#endif
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (fuse_route && dec_batch && n > 1 && NE == 256 && K == 8 && qwen4_bmg::verify(cs->get_device())) {
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                                  n, cs, err)) return false;
#if defined(STRATA_HIP_GFX906)
        } else if (dec_batch) {
            // gfx906: the Coder's 256-expert router (the native router is 512 x 10 only) for the whole window in one
            // multi-column BF16 projection and one top-k, bitwise the per-token calls (route_window_parity); ~3 ms
            // of a ~55 ms verify window on 2x MI50.  STRATA_ROUTE_PER_TOKEN=1: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
#endif
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        // STRATA_ROUTE_PRIOR: re-rank the window's rows with the resident table as a bias.  The router
        // above still produced the unbiased logits; only the top-k selection changes, and the weights
        // stay the unbiased softmax over the picked experts.
        if (const float rp = g_route_prior(); rp > 0.0f && hits_.d_res != nullptr && NE <= 512 && K <= 32)
            route_prior_topk(logits_ + tb * NE, hits_.d_res + l * g.n_expert, rp, (int) NE, (int) K,
                             ids_ + tb * K, w_ + tb * K, n, cs);
        if (expert_usage_counts_d_)
            count_expert_routes(cs, ids_ + tb * K, (int)(n * K), (int)l,
                                (int)g.n_expert, expert_usage_counts_d_);
        static const bool ep_self = [] { const char* v = std::getenv("STRATA_EP_SELF"); return v && v[0] == '1'; }();
        if (ar_on() && ep_on() && !ep_self && !ep_verify_) {   // expert parallelism: this card's entries only, the peer's are its own plan
            resident_plan_ep(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert,
                             ep_cfg_.res1_on0 + l * g.n_expert, 1, (int) g.n_expert, hits_.cache_base, slot_off_d_,
                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                             (long long) max_t_ * K, cs, m_plan_err_);
        } else if (ar_on()) {
            if (!route_planned && !w3_skip_old_plan) resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
#ifdef STRATA_Q4_LITE
        } else if (w4_stream_on) {
            if (sh_fork_late) {
                dpct::sync_barrier(ev_fork_, cs);
                (sh_cs_)->ext_oneapi_submit_barrier({*ev_fork_});
            }
#endif
        } else {
            if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              (uint32_t) ((l - lb_) * G + grp + 1), cs);
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, (uint32_t) ((l - lb_) * G + grp + 1), cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else if (!lean) {   // (lean: nobody reads the doorbell)
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
                if (publish_rotated) {
                    q4s_publish_rotated(*cs, xm, q4s_xr_ + size_t(tb) * N, n, ids_ + tb * K, layer_res,
                                        m_x_ + tb * N, m_ids_ + tb * K, m_seq_);
                } else
#endif
#endif
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (sh_fork_late) {
                dpct::sync_barrier(ev_fork_, cs);
                (sh_cs_)->ext_oneapi_submit_barrier({*ev_fork_});
            }
            if (step_hook_ && !step_hook_(l, grp)) { if (err.empty()) err = "verify: stepped serve failed"; return false; }
        }
        stamp(l, 17, grp);
#ifndef STRATA_Q4_LITE
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
#endif
        {
#ifndef STRATA_Q4_LITE
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            const bool qdedup_on = g_qdedup(cs) ||
                                   strata::kqp_b70::subfeature(cs->get_device(), "STRATA_VERIFY_QDEDUP");
#if defined(STRATA_HAVE_Q4S)
            const bool is_q4s = strata::kernels::cpu::expert_layout().native &&
                                (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                                strata::kernels::cpu::expert_layout().fmt[(size_t) l].gu_type == strata::core::kNativeTypeQ4s;
            qdedup = qdedup_on && !sh_fork && strata::kernels::cpu::expert_layout().native && !is_q4s;
#ifdef STRATA_Q4S_BMG_AOT
            if (is_q4s && q8_ffn && !sh_fork) qdedup = true; // shared expert only; Q4S uses the rotated FP32 rows below
#endif
#else
            qdedup = qdedup_on && !sh_fork && strata::kernels::cpu::expert_layout().native;
#endif
#endif
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
#ifdef STRATA_Q4_LITE
                if (!merged_down[grp].codes && !sg_ready && merge_available) {
                    qwen4_shared_prepare(xm, nat_xq_ + size_t(tb) * (N / 32) * 36, static_cast<const uint16_t*>(wgi->data),
                        nsw.gate_data, nsw.up_data, nsw.down_data, sh_gate_ + size_t(tb) * g.n_ff,
                        sh_up_ + size_t(tb) * g.n_ff, nsw.q8_1, sh_g_ + tb, n, merged_down[grp], cs);
#else
                merged_down[grp] = {};
                const auto& layout = strata::kernels::cpu::expert_layout();
                const bool lora_sh_l = strata::kernels::lora().covers(strata::kernels::LoraTarget::kShGate, l) ||
                                       strata::kernels::lora().covers(strata::kernels::LoraTarget::kShUp, l) ||
                                       strata::kernels::lora().covers(strata::kernels::LoraTarget::kShDown, l);
                if (!lora_sh_l && !w3_moe_on && merge_down_env && ar_on() && !ep_on() && G == 1 && !batch_rec_ && !remote_opt_ && !sh_fork && !sg_ready &&
                    !b60_layout_requested() && !env_on("STRATA_SYCL_EXPERT_STAGE") && qdedup && layout.native &&
                    N == 2048 && K == 8 && g.n_ff == 512 && dec_batch && native_moe_combine_enabled() &&
                    shared_expert_native_bf16_enabled() && nsw.gate_type == 8 && nsw.up_type == 8 && nsw.down_type == 8) {
                    const auto& f = layout.fmt[size_t(l)];
                    if (!f.had_gu && !f.had_d && qwen4_merge_down_supported(
                            native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), cs)) {
                        qwen4_shared_prepare(xm, nat_xq_ + size_t(tb) * (N / 32) * 36, static_cast<const uint16_t*>(wgi->data),
                            nsw.gate_data, nsw.up_data, nsw.down_data, sh_gate_ + size_t(tb) * g.n_ff,
                            sh_up_ + size_t(tb) * g.n_ff, nsw.q8_1, sh_g_ + tb, n, merged_down[grp], cs);
                    }
#endif
                }
                if (!merged_down[grp].codes) {
                    int shared_mode = (sg_ready ? 1 : 0) | (lfuse_on(n) && g_lfuse_pair() ? 2 : 0);
#ifdef STRATA_Q4S_BMG_AOT
                    if (is_q4s && !batch_rec_ && g_lfuse_pair()) shared_mode |= kQ4sCachedSharedPair;
#endif
                    shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                        sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                        qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                        shared_mode, -1, -1, l);
                }
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) dpct::sync_barrier(ev_join_, sh_cs_);
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
#if defined(STRATA_HAVE_Q4S)
            if (f.gu_type == strata::core::kNativeTypeQ4s) {
#ifdef STRATA_Q4_LITE
                if (!publish_rotated) strata::kernels::q4s_fwht128(xm, q4s_xr_ + (size_t) tb * N, n, (int) N, cs);
#else
                strata::kernels::q4s_fwht128(xm, q4s_xr_ + (size_t) tb * N, n, (int) N, cs);
#endif
            } else if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
#else
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
#endif
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn && !w3_skip_old_plan) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        if (ar_on() && ep_on()) {
            // expert parallelism: the ids and q8_1 rows go to the peer's inbox; the peer's graph waits for them, plans
            // and computes its own entries and sends their rows with this ring's return flag (ep_send_rows), which
            // post() waits for.  STRATA_EP_SELF=1 (a check, needs STRATA_EP_MIRROR=1): this card computes every entry.
            const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
            const size_t xq_bytes = (size_t) n * (N / 32) * 36;
            uint8_t* slot0 = ep_inbox_on0_ + (size_t) grp * ep_slot_bytes_;
            uint8_t* slot1 = ep_in1_ + (size_t) grp * ep_slot_bytes_;   // the inbox slot, copied past the caches
            ep_push(ids_ + tb * K, n * (int) K, nat_xq_ + (size_t) tb * (N / 32) * 36, xq_bytes, (int32_t*) slot0,
                    slot0 + ep_xq_off_, ep_inflag_on0_ + (size_t) ring * 16, ep_ctr0_, cs);
            ep_wait(ep_inflag1_ + (size_t) ring * 16, ep_ctr1_, ep_spin_, ep_err1_, ring, ep_q_);
            ep_copy_uncached(slot1, ep_inbox1_ + (size_t) grp * ep_slot_bytes_, ep_xq_off_ + xq_bytes, ep_q_);
            const int64_t capx = (int64_t) max_t_ * K, cap = (int64_t) n * K;
            int32_t* pl1 = ep_plan1_ + (size_t) grp * (size_t) (plan_i32_ + 16);
            resident_plan_ep((const int32_t*) slot1, (int) cap, (int) K, ep_cfg_.res0_on1 + l * g.n_expert,
                             ep_cfg_.res1 + l * g.n_expert, 2, (int) g.n_expert, ep_cfg_.cache_base1, ep_cfg_.slot_off1,
                             (long long) ep_cfg_.blob1, pl1, (long long) capx, ep_q_, ep_plan_err1_);
            const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
            NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (f.had_d) { L.had_block = f.had_block; L.d_signs = ep_had_sh1_; }
            native_expert_grouped(L, (const unsigned long long*) (pl1 + ptr_off), pl1 + 4, pl1, pl1 + 4 + capx + 1,
                                  pl1 + 4 + capx + 1 + capx, cap, cap, slot1 + ep_xq_off_, ep_scratch1_,
                                  ep_rows1_ + (size_t) tb * K * N, ep_q_, 0);
            ep_send_rows(ep_parts_on1_ + (size_t) tb * K * N, ep_rows1_ + (size_t) tb * K * N, (const int32_t*) slot1,
                         ep_cfg_.res0_on1 + l * g.n_expert, (int) cap, N, ep_done1_, ep_ret_on1_ + (size_t) ring * 16,
                         ep_ctr1_, ep_q_);
        }
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    const bool fuse_head_gr_env = [&] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        if (e != nullptr && e[0] != '\0') return e[0] == '1';
        // #11647: Alchemist (Arc A770, ACM != BMG) defaults STRATA_FUSE_HEAD_GR=1.
        return strata::intel_gpu_gen(cs->get_device()) == strata::IntelGpuGen::Alchemist;
    }();
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
#ifdef STRATA_SYCL_WORKLOAD_TRACE
        strata::workload_trace::ContextGuard layer_context(strata::workload_trace::context.position, n, l);
#endif
        strata::workload_trace::Scope layer_trace("decode.layer.post", cs, n, N);
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
#ifdef STRATA_Q4_LITE
        const bool hybrid = partial && dec_batch && native_moe_combine_enabled() &&
                            !sg_gated_[grp] && !merged_down[grp].codes;
#endif
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
            if (lay.native) {
#if defined(STRATA_HAVE_Q4S)
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down) or Q4S (.strata S_K)
                const auto& f = lay.fmt[(size_t) l];
                if (f.gu_type == strata::core::kNativeTypeQ4s) {
                    strata::kernels::q4s_expert_grouped(
                        gp, gs, gn, p_dst, p_tok,
                        gy > 0 ? gy : cap, cap,
                        q4s_xr_ + (size_t) tb * N,
                        q4s_gu_ + (size_t) tb * K * (size_t) (2 * g.n_ff),
                        q4s_act_ + (size_t) tb * K * (size_t) g.n_ff,
#ifdef STRATA_Q4_LITE
                        dst_buf, N, g.n_ff, cs, true);
#else
                        dst_buf, N, g.n_ff, cs);
#endif
                    return;
                }
#else
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
#endif
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                if(b60_single_actor_requested()&&b60_layout_requested()){
                    if(!lean||gy!=0)throw std::logic_error("B60 single staging needs the complete device plan");
                    b60_stage_single_experts(const_cast<unsigned long long*>(gp),gn,int(cap),f.gu_type,size_t(f.up_off),size_t(f.down_off),size_t(f.bytes),cs);
                }
                if (!b60_layout_requested() && gy == 0 && device_plan_ && env_on("STRATA_VERIFY_NO_HOST") &&
                    env_on("STRATA_SYCL_EXPERT_STAGE")) {
                    // NoHost device planning leaves no CPU/DMA owner of this existing workspace.
                    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                    uint8_t* stage = staging_ + (size_t)(grp * per) * lay.max_blob;
                    const char* batch_env = std::getenv("STRATA_SYCL_EXPERT_STAGE_GROUPS");
                    const char* copy_env = std::getenv("STRATA_SYCL_EXPERT_STAGE_COPY");
                    native_expert_grouped_staged(L,gp,gs,gn,p_dst,p_tok,cap,cap,
                        nat_xq_ + (size_t)tb * (N / 32) * 36,hit_scratch_,dst_buf,cs,
                        stage,(size_t)per * lay.max_blob,batch_env ? std::atoi(batch_env) : 8,
                        copy_env ? std::atoi(copy_env) : 0);
                } else {
                    native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                          nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
                }
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs);
            }
        };
        bool w3_moe_done = false;
#ifdef STRATA_Q4_LITE
        const bool w4_stream_on = !ar_on() && w4_stream_active_ && !batch_rec_ && !ep_on() && !remote_opt_ &&
                                  !step_hook_ && !always_publish_ && !expert_usage_counts_d_ && g_route_prior() <= 0.0f &&
                                  qwen4_xe2_w4_stream_ready(cs);
#endif
        const bool wait_sh_join = sh_stream_on() && !merge_down_env && !prof_on_ && !g_stepped &&
                                  sh_cs_ != &dpct::get_in_order_queue() && ev_fork_ != nullptr &&
                                  ev_join_ != nullptr;
        if (ar_on()) {
            stamp(l, 19, grp);
            if (!ep_on() && !batch_rec_ && !remote_opt_ && !merged_down[grp].codes && lay.native &&
                (size_t) l < lay.fmt.size() && !lay.fmt[(size_t) l].had_gu && !lay.fmt[(size_t) l].had_d) {
                const auto& f = lay.fmt[(size_t) l];
                w3_moe_done = qwen4_xe2_w3_try_moe_layer(
                    (int) l, f.gu_type, f.d_type, n, (int) N, (int) g.n_ff, (int) NE, (int) K,
                    logits_ + tb * NE, mixed_ + tb * N, shared_ + tb * N,
                    sg_gated_[grp] ? (sh_g_ + tb) : nullptr, bo_ + tb * N, cs,
                    wait_sh_join ? (void*) ev_join_ : nullptr);
            }
            if (w3_moe_done) {
                // Wave-3 single-launch router + grouped MoE + shared add already wrote bo_ + tb * N.
            } else if (merged_down[grp].codes) {
                const auto& f = lay.fmt[size_t(l)];
                const auto shape = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                const bool scatter = qwen4_bmg::iq4();
                const bool iq4 = f.gu_type == 23 && f.d_type == 12;
#ifdef STRATA_Q4_LITE
                const bool grouped_rows = !ep_on() && !batch_rec_ && strata::kqp_b70::enabled(cs->get_device());
                if (scatter && n >= (grouped_rows ? 1 : 4) && n <= 8 && iq4 && !f.had_gu && !f.had_d &&
#else
                if (scatter && n >= 4 && n <= 8 && iq4 && !f.had_gu && !f.had_d &&
#endif
                    !env_on("STRATA_GROUPED_V1") && hits_.d_res) {
                  merged_down[grp].expert_ids = ids_ + tb * K;
                  merged_down[grp].resident_slots = hits_.d_res + l * NE;
                  merged_down[grp].direct_cache = hits_.cache_base;
                  merged_down[grp].slot_offsets = slot_off_d_;
                  merged_down[grp].blob_stride = hits_.blob;
#ifdef STRATA_Q4_LITE
                  if (grouped_rows) merged_down[grp].partials = parts_out;
#ifdef STRATA_Q4S_BMG_AOT
                  // In one resident group post(l) is immediately followed by
                  // pre(l+1). Taps, PLE and layer handoffs may need bo_ sooner.
                  if (grouped_rows && default_gr() && !prof_on_ && !g_stepped && !dbgR_ && !qcnt_ &&
                      !trace_m_ && G == 1 && tb == 0 && n == T && lb_ == 0 && le_ == g.n_layers &&
                      N == 2048 && HC == 4 && g.hc_lr == 256 && qwen4_hc_columns_ && qwen4_hc_down_q8_ &&
                      qwen4_bmg::resident() && qwen4_bmg::hc() && !lay.sk && l + 1 < le_ &&
                      (l != 0 || !ple_on) && !cvec().covers(l) &&
                      (!tap_on_ || tap_block_ || l >= int64_t(tap_slot_.size()) || tap_slot_[size_t(l)] < 0)) {
                      merged_down[grp].to_hc = &routed;
                      const auto* norm = LayerView(wt, l + 1).get("hc_attn_norm.weight");
                      if (norm && norm->ne0 == N * HC) {
                          merged_down[grp].next_norm = static_cast<const float*>(norm->data);
                          merged_down[grp].next_inject = inj2_;
                      }
                  }
#endif
#endif
                }
                qwen4_grouped_merge_down(shape, p_ptr, p_start, p_counts, p_dst, p_tok, n,
                    nat_xq_ + size_t(tb) * (N / 32) * 36, hit_scratch_, merged_down[grp], w_ + tb * K, bo_ + tb * N, cs);
            } else grouped(p_ptr, p_start, p_counts, 0, parts_out);
            static const bool ep_self = [] { const char* v = std::getenv("STRATA_EP_SELF"); return v && v[0] == '1'; }();
            if (ep_on() && ep_verify_) {   // the check: this card computed every row; compare the peer's with them
                ep_wait(ep_ret0_ + (size_t) ring * 16, ep_ctr0_, ep_spin_, ep_err0_, ring, cs);
                ep_compare(parts_out, ep_rows0_ + (size_t) tb * K * N, ids_ + tb * K, hits_.d_res + l * g.n_expert,
                           (int) cap, N, ep_err0_ + 8, cs);
            } else if (ep_on() && !ep_self) {   // the peer's rows are in parts_ once its flag is up
                ep_wait(ep_ret0_ + (size_t) ring * 16, ep_ctr0_, ep_spin_, ep_err0_, ring, cs);
            }
            stamp(l, 20, grp);
#ifdef STRATA_Q4_LITE
        } else if (w4_stream_on && lay.native && (size_t) l < lay.fmt.size() &&
                   !lay.fmt[(size_t) l].had_gu && !lay.fmt[(size_t) l].had_d) {
            stamp(l, 19, grp);
            const auto& f = lay.fmt[(size_t) l];
            w3_moe_done = qwen4_xe2_w4_try_stream_moe_layer(
                (int) l, f.gu_type, f.d_type, n, (int) N, (int) g.n_ff, (int) NE, (int) K,
                logits_ + tb * NE, mixed_ + tb * N, shared_ + tb * N,
                sg_gated_[grp] ? (sh_g_ + tb) : nullptr, bo_ + tb * N, cs,
                wait_sh_join ? (void*) ev_join_ : nullptr);
            if (!w3_moe_done) {
                err = "verify: Wave-4 partial-VRAM expert stream dispatch failed";
                return false;
            }
            stamp(l, 20, grp);
#endif
        } else {
            if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                if (!lean) wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs, m_wrec_, kWaitDevicePlan);
                if (!lean) copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
                if (publish_rotated) {
                    q4s_read_plan(*cs, m_flagA_, ring, m_wrec_, m_plan_ + size_t(grp) * plan_i32_, pl, plan_i32_);
                } else
#endif
                {
                    wait_flag_ge(m_flagA_, ring, cs, m_wrec_, kWaitPlan);
                    copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
#else
                wait_flag_ge(m_flagA_, ring, cs, m_wrec_, kWaitPlan);   // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
#endif
            }
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out);
            stamp(l, 20, grp);
            // stepped mode: the plan copy + VRAM groups end a segment, so they run while the CPU computes its rows
            if (step_hook2_ && !step_hook2_(l, grp)) { if (err.empty()) err = "verify: stepped split failed"; return false; }
#ifdef STRATA_Q4_LITE
            // The SYCL planner excludes S_K from the PCIe group even if a request
            // sets pcie_frac. Keep the host plan and CPU row waits on this path.
#endif
            if (device_plan_) { if (!lean) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs, m_wrec_, kWaitDevicePlan); }
#ifdef STRATA_Q4_LITE
            else if (!partial) wait_flag_ge(m_flagB_, ring, cs, m_wrec_, kWaitPcie);
            if (!partial && !lean && sink_.pcie_mode == 2) {      // stage it with a copy kernel, then point at staging
#else
            else wait_flag_ge(m_flagB_, ring, cs, m_wrec_, kWaitPcie);   // the PCIe share is in staging (DMA) or mapped
            if (!lean && sink_.pcie_mode == 2) {                 // stage it with a copy kernel, then point at staging
#endif
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
#ifdef STRATA_Q4_LITE
            if (!partial && !lean) grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out);
#else
            if (!lean) grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out);   // (lean: the device plan leaves it empty)
#endif
            stamp(l, 22, grp);
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                if (!lean) wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs, m_wrec_, kWaitDevicePlan);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                wait_flag_ge(m_flag_, ring, cs, m_wrec_, kWaitRows);   // the CPU's share is in the mapped rows
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
#ifdef STRATA_Q4_LITE
                else if (!hybrid && dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
#else
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
#endif
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
#ifdef STRATA_Q4_LITE
                else if (!hybrid)
#else
                else
#endif
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
#ifdef STRATA_Q4_LITE
            if (!hybrid) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
#else
            moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
#endif
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (!w3_moe_done && wait_sh_join) {
            cs->ext_oneapi_submit_barrier({*ev_join_});
        }
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
        if (!w3_moe_done && hybrid) {
            static std::once_flag announced;
            std::call_once(announced, [] { std::fputs("strata verify: Q4S hybrid sum active\n", stderr); });
            q4s_hybrid_sum(*cs, hit_out, m_ymiss_, p_dst, p_counts + 1, w_, shared_, bo_, n);
        } else
#endif
#endif
        if (!w3_moe_done && !merged_down[grp].codes) {
            if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
                try {
                    native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else
            if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
                try {
                    native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else
            for (int t = tb; t < te; ++t) {
                MoEBuffers mb = ss.moe;
                mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
                if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
            }
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        stamp(l, 24, grp);
        if (tap_on_ && !tap_block_ && !batch_rec_ && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of the hc streams,
            // all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
        }
#ifdef STRATA_SYCL_WORKLOAD_TRACE
        if (auto audit = routing_audits.find(this); audit != routing_audits.end())
            cs->memcpy(audit->second->slot(l, grp), pl, (size_t)plan_i32_ * sizeof(int32_t));
#endif
        if (l == g.n_layers - 1) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (dbgR_ && grp == 0) {   // recorded into the window graph as memcpy nodes
                cs->memcpy(dbgR_ + (size_t) l * N, Rt(0), (size_t) N * 4);
                cs->memcpy(dbgM_ + (size_t) l * N, mixed_, (size_t) N * 4);
            }
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
        }
#ifdef STRATA_Q4_LITE
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = (hand_out_local_ != nullptr ? hand_out_local_ : hand_out_) + (size_t) hrow0 * HB;
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
#ifdef STRATA_Q4_LITE
        float* hout = (hand_out_local_ != nullptr ? hand_out_local_ : hand_out_) + (size_t) hrow0 * HB;
#else
        float* hout = hand_out_ + (size_t) hrow0 * HB;
#endif
#endif
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        bool b60_head_q8=false;
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N; if(b60_gr_q8_requested() && T==1)a.q8_mixed=xq_+size_t(t)*(N/32)*36;
            }
            b60_head_q8=fused_gr_read_multi(fa, T, xn_, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N; if(b60_gr_q8_requested() && T==1)a.q8_mixed=xq_+size_t(t)*(N/32)*36;
            }
            b60_head_q8=fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rt(t); fa[t].R_out = Rt(t); fa[t].apply = false;
                fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
                fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
                fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = head_mixed_ + t * N; if(b60_gr_q8_requested() && T==1)fa[t].q8_mixed=xq_+size_t(t)*(N/32)*36;
            }
            b60_head_q8=fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            const bool lora_head = strata::kernels::lora().covers(strata::kernels::LoraTarget::kHead);   // it adds to the logits: no pick inside the product
            const bool use_vhead_bp = !lora_head && vhead_bp_ && vhead_bp_->ready() &&
                                      std::getenv("STRATA_LOGITS_DUMP") == nullptr &&
                                      std::getenv("STRATA_DBG_NAN") == nullptr;
#ifdef STRATA_Q4_LITE
            const bool want_greedy_q6 = !lora_head && !use_vhead_bp && greedy_head_ && T <= 8 && !batch_rec_ && !prof_on_ &&
                                        std::getenv("STRATA_LOGITS_DUMP") == nullptr &&
                                        std::getenv("STRATA_DBG_NAN") == nullptr;
            const bool use_w4_head = !lora_head && !use_vhead_bp && !want_greedy_q6 &&
#else
            const bool use_w4_head = !lora_head && !use_vhead_bp &&
#endif
                                     strata::kernels::qwen4_xe2_w4_head_ready(
                                         head_->type(), head_->weights(), (int) n_vocab_, (int) N, T, cs) &&
                                     std::getenv("STRATA_LOGITS_DUMP") == nullptr &&
                                     std::getenv("STRATA_DBG_NAN") == nullptr;
            try {
                if (use_w4_head && strata::kernels::qwen4_xe2_w4_try_head_argmax(head_mixed_, T, m_out_, cs)) {
                    stamp(g.n_layers, 1, 0);
                    return true;
                }
                if(!b60_head_q8)native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                if (use_vhead_bp) {
                    vhead_bp_->argmax(xq_, T, m_out_, cs);
                } else {
#ifdef STRATA_Q4_LITE
                    // A sampled or penalized request gets full logits after replay.
                    // The captured greedy argmax never depends on sampler state.
                    const bool filtered = want_greedy_q6 &&
                        qwen4_greedy::select(head_->weights(), greedy_head_, greedy_scale_, T, xq_, head_logits_, *cs);
                    if (T <= 8 && !batch_rec_) filtered_q6_[T] = filtered;
                    if (filtered && multi_block_head_ops()) {
                        // Split the 248,320-way greedy pick over the existing zeroed
                        // scratch. Sampling with penalties still gets full logits.
                        argmax_rows(head_logits_, T, int(n_vocab_), arg_scratch_, m_out_, cs);
                        stamp(g.n_layers, 1, 0);
                        return true;
                    }
                    if (!filtered)
                        native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
#else
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
#endif
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
            if (use_vhead_bp) {
                stamp(g.n_layers, 1, 0);
                return true;
            }
        }
        {
            const int64_t head_slot = strata::kernels::lora().slot(strata::kernels::LoraTarget::kHead);
            if (strata::kernels::lora().covers(head_slot)) {
                if (strata::kernels::lora().n_out[(size_t) head_slot] != n_vocab_) {
                    err = "verify: the LoRA head adapter has " +
                          std::to_string((long long) strata::kernels::lora().n_out[(size_t) head_slot]) +
                          " rows, the head " + std::to_string((long long) n_vocab_);
                    return false;
                }
                try {
                    strata::kernels::lora_apply(head_slot, head_mixed_, N, T, head_logits_, n_vocab_, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify head lora: ") + e.what();
                    return false;
                }
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (argmax_rows_wanted()) {   // sm_80 to sm_89: the pick over many blocks a row (bitwise the one-block kernel's)
            argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
        }
    }
    stamp(g.n_layers, 1, 0);
    return true;
}

// SYCL port: a failed queue wait reported as what it was.  DPCT_CHECK_ERROR keeps only "error" from the SYCL
// exception and drops the device, which made a pipelined-window failure on a layer split impossible to place:
// the same text came from either card and from any of the four verifiers.  These helpers say which, and
// diagnose Level Zero UR_RESULT_ERROR_DEVICE_LOST (#6445) cleanly instead of unwinding into std::terminate.
static dpct::err0 queue_wait_diag(sycl::queue *cs, int dev, const char *what, std::string *detail = nullptr) {
    if (cs == nullptr) return dpct::default_error;
    try {
        cs->wait();
        return dpct::success;
    } catch (std::exception const &e) {
        const std::string msg = e.what();
        const bool lost = strata::is_device_lost(msg);
        if (lost) strata::mark_device_lost();
        std::string qdev = "<unknown>";
        try { qdev = cs->get_device().get_info<sycl::info::device::name>(); } catch (...) {}
        std::fprintf(stderr, "strata verify: %s: the queue wait failed on verifier device %d (queue device: %s): %s\n",
                     what, dev, qdev.c_str(), msg.c_str());
        if (lost)
            std::fprintf(stderr, "strata verify: GPU device lost during %s. %s\n", what, strata::device_lost_hint());
        std::fflush(stderr);
        if (detail != nullptr) {
            *detail = std::string(what) + ": " + msg;
            if (lost) *detail += std::string(" -- ") + strata::device_lost_hint();
        }
        return dpct::default_error;
    }
}

static void record_verify_sycl_exception(const char *what, int dev, const sycl::exception &exc,
                                         std::atomic<bool> &released, std::string &err) {
    const std::string msg = exc.what();
    const bool lost = strata::is_device_lost(msg);
    if (lost) {
        strata::mark_device_lost();
        released.store(true);
    }
    std::fprintf(stderr, "strata verify: %s failed on verifier device %d: %s\n", what, dev, msg.c_str());
    if (lost)
        std::fprintf(stderr, "strata verify: GPU device lost during %s. %s\n", what, strata::device_lost_hint());
    std::fflush(stderr);
    err = std::string("verify: ") + what + ": " + msg;
    if (lost) err += std::string(" -- ") + strata::device_lost_hint();
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  layer entry to hc0 down", "  hc0 down", "  hc0 up", "", "", ""};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
#ifdef STRATA_Q4_LITE
    if (w4_stream_active_ && h_res_ != nullptr && cs_ != nullptr) {
        strata::kernels::qwen4_xe2_w4_stream_refresh_slots(h_res_, hits_.cache_base, hits_.slot_off, hits_.blob, cs_);
    }
#endif
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    const int32_t* r1 = ep_on() && ep_cfg_.h_res1 != nullptr ? ep_cfg_.h_res1 + lb_ * ne : nullptr;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r1 != nullptr && r[i] < 0 ? r1[i] : r[i]);   // the peer's count
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
        if (!off && !ep_on() && cs_ != nullptr && strata::kernels::qwen4_xe2_w3_moe_enabled(cs_)) {
            strata::kernels::qwen4_xe2_w3_refresh_moe_slots(h_res_, hits_.cache_base, hits_.slot_off, hits_.blob, cs_);
        }
    }
}

bool Verifier::capture_segments(int T, std::string& err) try {
    if (!seg_[T].empty()) return true;
    // every segment's payload is read after the segment drained: its publishes store plainly (elementwise.dp.cpp)
    struct PlainPayload {
        PlainPayload() { strata::kernels::doorbell_plain_payload(!window_host_uncached()); }
        ~PlainPayload() { strata::kernels::doorbell_plain_payload(false); }
    } plain_payload;
    namespace sx = sycl::ext::oneapi::experimental;
    auto close_segment = [&]() -> bool {
        dpct::experimental::command_graph_ptr gph = nullptr;
        dpct::experimental::end_recording(cs_, &gph);
        if (gph == nullptr) { err = "verify: segment capture produced no graph"; return false; }
        seg_[T].push_back(new sx::command_graph<sx::graph_state::executable>(gph->finalize()));
        delete gph;
        return true;
    };
    auto boundary = [&](int64_t l, int grp, char kind) -> bool {
        if (!close_segment()) return false;
        seg_at_[T].push_back({l, grp});
        seg_kind_[T].push_back(kind);
        dpct::experimental::begin_recording(cs_);
        return true;
    };
    dpct::experimental::begin_recording(cs_);
    step_hook_ = [&](int64_t l, int grp) { return boundary(l, grp, 1); };
    static const bool split_on = [] { const char* e = std::getenv("STRATA_VERIFY_SPLIT"); return !(e && e[0] == '0'); }();
    if (split_on) step_hook2_ = [&](int64_t l, int grp) { return boundary(l, grp, 0); };
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    step_hook_ = nullptr;
    step_hook2_ = nullptr;
    const bool closed = close_segment();
    if (!ok || !closed) {
        for (auto* e : seg_[T]) delete e;
        seg_[T].clear(); seg_at_[T].clear(); seg_kind_[T].clear();
        if (err.empty()) err = "verify: segment capture: " + rerr;
        return false;
    }
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr)
        std::fprintf(stderr, "strata verify: the %d-token window as %zu graph segments\n", T, seg_[T].size());
    return true;
}
catch (sycl::exception const& exc) {
    err = std::string("verify: segment capture: ") + exc.what();
    return false;
}

// ---- SYCL port: expert parallelism (ep_kernels.hpp) ----------------------------------------------------------------
bool Verifier::ep_init(std::string& err) {
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, K = ss_->k, MT = max_t_;
    const int d0 = device_, d1 = ep_cfg_.device;
    if (!strata::kernels::cpu::expert_layout().native) { err = "verify: expert parallel needs a native pack"; return false; }
    if (!all_resident_) {
        err = "verify: expert parallel: some experts are on neither card (every expert must be in one card's VRAM)";
        return false;
    }
    if (d1 < 0 || d1 == d0 || ext_stream_ != nullptr) {   // not with pipelined windows
        err = "verify: expert parallel needs a second card and no pipelined windows";
        return false;
    }
    if (const char* v = std::getenv("STRATA_EP_SPIN_MAX")) ep_spin_ = (uint32_t) std::strtoul(v, nullptr, 10);
    auto align = [](size_t b) { return (b + 255) / 256 * 256; };
    ep_xq_off_ = align((size_t) MT * K * 4);
    ep_slot_bytes_ = ep_xq_off_ + align((size_t) MT * (N / 32) * 36);
    const size_t flag_bytes = (size_t) (g.n_layers * 2 + 2) * 64;   // a 64-byte line per ring (G <= 2)
    auto* inbox = new EpRegion, *inflag = new EpRegion, *parts = new EpRegion, *ret = new EpRegion;
    ep_inbox_ = inbox; ep_inflag_ = inflag; ep_parts_ = parts; ep_ret_ = ret;
    if (!ep_region_alloc(d1, d0, 2 * ep_slot_bytes_, *inbox, err) || !ep_region_alloc(d1, d0, flag_bytes, *inflag, err) ||
        !ep_region_alloc(d0, d1, (size_t) MT * K * N * 4, *parts, err) || !ep_region_alloc(d0, d1, flag_bytes, *ret, err))
        return false;
    ep_inbox1_ = (uint8_t*) inbox->local;   ep_inbox_on0_ = (uint8_t*) inbox->remote;
    ep_inflag1_ = (uint32_t*) inflag->local; ep_inflag_on0_ = (uint32_t*) inflag->remote;
    ep_ret0_ = (uint32_t*) ret->local;       ep_ret_on1_ = (uint32_t*) ret->remote;
    ep_rows0_ = (float*) parts->local;       ep_parts_on1_ = (float*) parts->remote;
    // the peer writes its rows straight into parts_; the two checks keep this card's own rows apart from them
    static const bool self = [] { const char* v = std::getenv("STRATA_EP_SELF"); return v && v[0] == '1'; }();
    if (!ep_verify_ && !self) parts_ = ep_rows0_;
    ep_ctr0_ = sycl::malloc_device<uint32_t>(16, *cs_);
    cs_->memset(ep_ctr0_, 0, 64).wait();
    ep_err0_ = (uint32_t*) strata::host_malloc_polled(64, *cs_);
    std::memset(ep_err0_, 0, 64);
    {
        const OnDevice on(d1);
        ep_q_ = dpct::get_current_device().create_queue(true);
        ep_ctr1_ = sycl::malloc_device<uint32_t>(16, *ep_q_);
        ep_plan1_ = sycl::malloc_device<int32_t>((size_t) 2 * (plan_i32_ + 16), *ep_q_);
        ep_in1_ = sycl::malloc_device<uint8_t>(2 * ep_slot_bytes_, *ep_q_);
        ep_rows1_ = sycl::malloc_device<float>((size_t) MT * K * N, *ep_q_);
        ep_done1_ = sycl::malloc_device<uint32_t>(16, *ep_q_);
        if (ep_done1_ != nullptr) ep_q_->memset(ep_done1_, 0, 64).wait();
        ep_scratch1_ = sycl::malloc_device<uint8_t>(strata::kernels::native_expert_scratch_bytes(MT * K, g.n_ff), *ep_q_);
        ep_had_sh1_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
        ep_q_->memset(ep_ctr1_, 0, 64).wait();
        ep_err1_ = (uint32_t*) strata::host_malloc_polled(64, *ep_q_);
        ep_plan_err1_ = (uint32_t*) strata::host_malloc_polled(64, *ep_q_);
        std::memset(ep_err1_, 0, 64);
        std::memset(ep_plan_err1_, 0, 64);
    }
    if (ep_plan1_ == nullptr || ep_in1_ == nullptr || ep_rows1_ == nullptr || ep_done1_ == nullptr || ep_scratch1_ == nullptr || ep_ctr0_ == nullptr || ep_ctr1_ == nullptr) {
        err = "verify: expert parallel: device buffers failed";
        return false;
    }
    std::fprintf(stderr, "strata verify: expert parallel with card %d: the peer computes the experts this card does not hold "
                         "(inbox %.1f KiB per group, spin bound %u)\n", d1, ep_slot_bytes_ / 1024.0, ep_spin_);
    return true;
}

void Verifier::ep_free() {
    if (!ep_on()) return;
    try {
        if (ep_q_ != nullptr) ep_q_->wait();
        for (auto& x : ep_exec_) { delete x; x = nullptr; }
        for (auto& kv : ep_exec_bm_) delete kv.second;
        ep_exec_bm_.clear();
        for (void** r : {&ep_inbox_, &ep_inflag_, &ep_parts_, &ep_ret_})
            if (*r != nullptr) { ep_region_free(*(EpRegion*) *r); delete (EpRegion*) *r; *r = nullptr; }
        if (ep_q_ != nullptr) {
            for (void* p : {(void*) ep_ctr1_, (void*) ep_plan1_, (void*) ep_in1_, (void*) ep_rows1_, (void*) ep_done1_,
                            (void*) ep_scratch1_})
                if (p) sycl::free(p, *ep_q_);
            for (uint32_t* p : {ep_err1_, ep_plan_err1_}) if (p) strata::host_free_polled(p, *ep_q_);
        }
        if (ep_ctr0_ != nullptr) sycl::free(ep_ctr0_, *cs_);
        if (ep_err0_ != nullptr) strata::host_free_polled(ep_err0_, *cs_);
    } catch (...) {}   // at process exit the context can already be gone (see ~Verifier)
    ep_q_ = nullptr; ep_ctr0_ = ep_ctr1_ = nullptr; ep_plan1_ = nullptr; ep_in1_ = nullptr; ep_rows1_ = nullptr; ep_done1_ = nullptr; ep_scratch1_ = nullptr;
    ep_err0_ = ep_err1_ = ep_plan_err1_ = nullptr;
}

bool Verifier::ep_check(std::string& err) {
    // the peer's last node (a flag store) may still be in flight when this card's window is done: it is the only
    // thing left on the peer's queue, so this wait is short
    ep_q_->wait();
    if (ep_verify_) {   // STRATA_EP_VERIFY: the peer's rows that differed from this card's own, per window and in all
        static uint64_t total = 0, windows = 0, bad_windows = 0;
        const uint32_t m = *(volatile uint32_t*) (ep_err0_ + 8);
        *(volatile uint32_t*) (ep_err0_ + 8) = 0;
        total += m; ++windows; bad_windows += m != 0;
        if (m != 0 || (windows & 63) == 0)
            std::fprintf(stderr, "strata verify: EP check: %u rows differ in this window; %llu rows in %llu of %llu windows\n",
                         m, (unsigned long long) total, (unsigned long long) bad_windows, (unsigned long long) windows);
    }
    const uint32_t e0 = *(volatile uint32_t*) ep_err0_, e1 = *(volatile uint32_t*) ep_err1_,
                   pe = *(volatile uint32_t*) ep_plan_err1_;
    if (e0 == 0 && e1 == 0 && pe == 0) return true;
    *(volatile uint32_t*) ep_err0_ = 0;
    *(volatile uint32_t*) ep_err1_ = 0;
    *(volatile uint32_t*) ep_plan_err1_ = 0;
    char b[256];
    std::snprintf(b, sizeof b, "verify: expert parallel: %s (ring %u / %u, plan error %u)",
                  pe ? "the peer met an expert on neither card" : "a wait for the other card ran to its bound", e0, e1, pe);
    err = b;
    return false;
}

bool Verifier::capture(int T, std::string &err) try {
    // stepped mode: the doorbell window as segments; the all-resident (zero-doorbell) graph has no serves and is
    // captured whole below, its one host flag raised before launch (run)
    if (g_stepped && !ar_on() && !verify_eager_on()) return capture_segments(T, err);
    dpct::experimental::command_graph_exec_ptr &exec_t =
        ar_off_ ? exec_nr_[T] : exec_[T];
    if (exec_t != nullptr) return true;
    if (verify_eager_on()) return true;   // SYCL port: no graph, run() replays the body
    if (ep_on() && ar_off_) {
        err = "verify: expert parallel: an expert is on neither card (a prompt loan, a shrink or a swap)";
        return false;
    }
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin capture failed";
        return false;
    }
    // expert parallelism: the peer's half of the window records into a graph of its own on its queue
    if (ep_on() && DPCT_CHECK_ERROR(dpct::experimental::begin_recording(ep_q_)) != 0) {
        err = "verify: expert parallel: begin capture on the peer failed";
        return false;
    }
    std::string rerr;
#ifdef STRATA_Q4_LITE
    bool gdn_rejected = false;
    const bool ok = record_window(T, cs_, rerr, &gdn_rejected);
#else
    const bool ok = record_window(T, cs_, rerr);
#endif
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce =
        DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    dpct::experimental::command_graph_ptr graph1 = nullptr;
    const dpct::err0 ce1 = ep_on() ? DPCT_CHECK_ERROR(dpct::experimental::end_recording(ep_q_, &graph1)) : 0;
    if (!ok || ce1 != 0) {
        if (graph) delete (graph);
        if (graph1) delete (graph1);
#ifdef STRATA_Q4_LITE
        if (gdn_rejected && ce == 0 && !ep_on()) {
            // No work from this capture has run. A previous width may still
            // own accepted rows. Drain it before reverting the entire session.
            if (!wait_commit(err)) return false;
            cs_->wait_and_throw();
            for (auto& e : exec_) { delete e; e = nullptr; }
            for (auto& e : exec_nr_) { delete e; e = nullptr; }
            delete commit_exec_;
            commit_exec_ = nullptr;
            if (gdn_history_) sycl::free(gdn_history_, *cs_);
            gdn_history_ = nullptr;
            gdn_single_ = false;
            std::fprintf(stderr, "strata verify: Qwen4 tiled GDN unavailable, using the regular commit path\n");
            return capture(T, err);
        }
#endif
        err = !ok ? rerr : "verify: expert parallel: end capture on the peer failed";
        return false;
    }
    if (graph1 != nullptr) {
        ep_exec_[T] = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(graph1->finalize());
        delete graph1;
    }
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (ce != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("verify: end capture: ") +
              dpct::get_error_string_dummy(ce);
        return false;
    }
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        dpct::experimental::get_nodes(graph, nullptr, &nn);
        std::vector<dpct::experimental::node_ptr> nodes(nn);
        dpct::experimental::get_nodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (dpct::experimental::node_ptr nd : nodes) {
            sycl::ext::oneapi::experimental::node_type ty;
            ty = nd->get_type();
            std::string name = "type" + std::to_string((int) ty);
            if (ty == sycl::ext::oneapi::experimental::node_type::kernel) {
                name = "kernel";   // SYCL: no kernel-name introspection on graph nodes
            } else if (ty == sycl::ext::oneapi::experimental::node_type::memcpy)
                name = "memcpy";
            else if (ty == sycl::ext::oneapi::experimental::node_type::memset)
                name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
    }
    const dpct::err0 ie = DPCT_CHECK_ERROR(
        exec_t = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(
            graph->finalize()));
    delete (graph);
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (ie != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("verify: instantiate: ") +
              dpct::get_error_string_dummy(ie);
        return false;
    }
    /*
    DPCT1007: Migration of cudaGraphUpload is not supported.
    */
    const dpct::err0 ue = 0;   // no cudaGraphUpload on SYCL: a finalized command_graph is already resident
    const dpct::err0 us = DPCT_CHECK_ERROR(cs_->wait());
    std::fprintf(
        stderr,
        "strata verify: captured the %d-token window (upload %s, sync %s)\n", T,
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        dpct::get_error_string_dummy(ue), dpct::get_error_string_dummy(us));
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::record_commit(dpct::queue_ptr cs, std::string &err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        static const bool batch_commit = [] {
            const char* value = std::getenv("STRATA_COMMIT_BATCH");
            return !value || value[0] != '0';
        }();
        static const bool state_only = [] {
            const char* value = std::getenv("STRATA_SYCL_GDN_STATE_COMMIT");
            return value && value[0] == '1';
        }();
        bool gdn_batched = false;
        if (strata::kernels::qwen4_xe2_w3_gdn_commit_all(commit_, cs_)) {
            gdn_batched = true;
        } else if (batch_commit && !state_only && g.ssm_d_conv == 4 && qwen4_bmg::dense_gdn() &&
            qwen4_bmg::verify(cs_->get_device())) {
            int n_gdn = 0;
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            }
            if (ok && n_gdn > 0) {
                const int64_t state_floats = g.ssm_state_size * HV * g.ssm_state_size;
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + size_t(gdn_index - ss.gdn_ord0) * gdn_floats, gdn_floats,
                    state_floats, qkv_L_ + size_t(gdn_index) * MT * C, MT * C,
                    h_L_ + size_t(gdn_index) * MT * C, MT * C, gate_L_ + size_t(gdn_index) * MT * HV,
                    beta_L_ + size_t(gdn_index) * MT * HV, MT * HV,
#ifdef STRATA_Q4_LITE
                    int(C), int(g.ssm_k_heads), int(HV), int(MT), n_gdn, commit_, cs_, gdn_history_ != nullptr);
#else
                    int(C), int(g.ssm_k_heads), int(HV), int(MT), n_gdn, commit_, cs_);
#endif
            }
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (gdn_batched && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                if (gdn_batched) {
                    ++gdn_index;
                    continue;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs);
                static const bool state_only = [] { const char* e=std::getenv("STRATA_SYCL_GDN_STATE_COMMIT"); return e && e[0]=='1'; }();
                if(state_only)
                    gdn_commit_state_multi(state,h_L_+(size_t)gdn_index*MT*C,(int)C,
                        gate_L_+(size_t)gdn_index*MT*HV,beta_L_+(size_t)gdn_index*MT*HV,
                        (int)g.ssm_k_heads,(int)HV,(int)MT,commit_,cs);
                else {
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                }
                ++gdn_index;
            } else if (qsa_batched) {
                ++qsa_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    return ok;
}

bool Verifier::capture_commit(std::string &err) try {
    if (commit_exec_ != nullptr || sycl_no_graph_on()) return true;
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin commit capture failed";
        return false;
    }
    const bool ok = record_commit(cs_, err);
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce =
        DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    if (!ok) {
        if (graph) delete (graph);
        return false;
    }
    if (ce != 0 ||
        DPCT_CHECK_ERROR(
            commit_exec_ = new sycl::ext::oneapi::experimental::command_graph<
                sycl::ext::oneapi::experimental::graph_state::executable>(
                graph->finalize())) != 0) {
        if (graph) delete (graph);
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        err = std::string("verify: commit capture: ") +
              dpct::get_error_string_dummy(ce);
        return false;
    }
    delete (graph);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        h_tok_pos_[t] = pos_t;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    for (int _i = 1; _i <= 8; ++_i) ((volatile uint32_t*) h_seq_)[_i] = 0;   /* + the payload tags/checksums */
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    wait_record_arm(h_wrec_, ++wepoch_);   // #5160: this window's wait record (the previous window has completed)
    wpool_ms_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    if (!verify_eager_on()) {   // eager (SYCL port): prof_h_ already holds the host clocks
        // SYCL port: the stamps are written by kernels on THIS verifier's stream, so the readback has to ride the
        // same stream.  The device's default queue is neither ordered after the window nor necessarily this
        // stage's device (a layer split), so reading there could return the previous window's stamps or another
        // card's memory - which is why the table was only ever printed in the eager mode before.
        const strata::core::OnDevice on_device(device_);
        cs_->memcpy(prof_h_.data(), prof_, prof_h_.size() * 8).wait();
    }
    accumulate_profile(prof_h_.data());
    if (prof_S_ > 0) {   // a batch window: its table (run() prints only its own windows)
        static const long long every = [] {
            const char* e = std::getenv("STRATA_VERIFY_PROFILE_EVERY");
            return e ? std::atoll(e) : 0LL;
        }();
        if (every > 0 && prof_windows_ >= every) {
            std::fprintf(stderr, "verify stages batch window of %d rows (ms/window over %lld, GPU clock):%s\n", prof_S_,
                         (long long) prof_windows_, profile_report().c_str());
            std::fflush(stderr);
        }
    }
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
#ifdef STRATA_Q4_LITE
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: layer entry to down (includes any PLE work)
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

void Verifier::sync_handoff_in(int hrow0, int n_rows) const {
    if (hand_in_local_ == nullptr || hand_in_ == nullptr || n_rows <= 0) return;
    const size_t HB = (size_t) Verifier::handoff_floats(*g_);
    std::memcpy(hand_in_local_ + (size_t) hrow0 * HB, hand_in_ + (size_t) hrow0 * HB,
                (size_t) n_rows * HB * sizeof(float));
}

void Verifier::sync_handoff_out(int hrow0, int n_rows) const {
    if (hand_out_local_ == nullptr || hand_out_ == nullptr || n_rows <= 0) return;
    const size_t HB = (size_t) Verifier::handoff_floats(*g_);
    std::memcpy(hand_out_ + (size_t) hrow0 * HB, hand_out_local_ + (size_t) hrow0 * HB,
                (size_t) n_rows * HB * sizeof(float));
}
#else
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: layer entry to down (includes any PLE work)
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

#ifdef STRATA_Q4_LITE
void Verifier::sync_handoff_in(int hrow0, int n_rows) const {
    if (hand_in_local_ == nullptr || hand_in_ == nullptr || n_rows <= 0) return;
    const size_t HB = (size_t) Verifier::handoff_floats(*g_);
    std::memcpy(hand_in_local_ + (size_t) hrow0 * HB, hand_in_ + (size_t) hrow0 * HB,
                (size_t) n_rows * HB * sizeof(float));
}

void Verifier::sync_handoff_out(int hrow0, int n_rows) const {
    if (hand_out_local_ == nullptr || hand_out_ == nullptr || n_rows <= 0) return;
    const size_t HB = (size_t) Verifier::handoff_floats(*g_);
    std::memcpy(hand_out_ + (size_t) hrow0 * HB, hand_out_local_ + (size_t) hrow0 * HB,
                (size_t) n_rows * HB * sizeof(float));
}
#endif
#endif

bool Verifier::run(int T, const int32_t *tokens, int64_t pos0, PoolMultiFn pool,
                   void *user, int32_t *out, std::string &err) try {
    using namespace strata::kernels;
    strata::kprof::phase("decode");
    prof_S_ = 0;
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (ss.shared_kv && !shared_kv_prepare_write(ss, pos0, T, (void*) cs_, err)) return false;
    refresh_ar();
#ifdef STRATA_Q4_LITE
    if (!gdn_history_ && !gdn_single_ && !gdn_tiled_ &&
        strata::kernels::qwen4_xe2_w3_gdn_decode_enabled(cs_) && ss.gdn_state != nullptr) {
#else
    if (strata::kernels::qwen4_xe2_w3_gdn_decode_enabled(cs_) && ss.gdn_state != nullptr) {
#endif
        const uint64_t gf = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                            (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        strata::kernels::qwen4_xe2_w3_gdn_ensure_synced(ss.gdn_state, ss.gdn_ord0, gf, pos0, cs_);
    }
#ifdef STRATA_Q4_LITE
    // A multi-row prompt tail still uses the ordinary state representation.
    if (gdn_single_ && gdn_tiled_ && T != 1 && !wait_commit(err)) return false;
#ifdef STRATA_Q4S_BMG_AOT
    if (!q4s_hc_sources_.empty()) {
        const auto epoch = qwen4_bmg::q4s_workspace_epoch.load(std::memory_order_relaxed);
        if (q4s_hc_epoch_ != epoch) {
            q4s_hc::pack_workspace<false>(*cs_, q4s_hc_sources_.data(), q4s_hc_);
            q4s_hc_epoch_ = epoch;
        }
    }
#endif
#endif
    if (!capture(T, err) || !capture_commit(err)) return false;
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!staged_) stage_inputs(T, tokens, pos0);
#ifdef STRATA_Q4_LITE
    if (!gdn_tiled_ && (gdn_history_ || (gdn_single_ && T == 1))) {
        // Keep this outside the captured graph. Consecutive windows share
        // the tiled state until a session read or a request boundary.
        const int64_t stride = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                               g.ssm_conv_channels * (g.ssm_d_conv - 1);
        gdn_qwen4_begin(ss.gdn_state, stride, int(g.n_gdn_layers()), cs_);
        gdn_tiled_ = true;
    }
    if (gdn_history_) h_tok_[T] = gdn_kept_;
    staged_ = false;
    sync_handoff_in(0, T);
#else
    staged_ = false;
#ifdef STRATA_Q4_LITE
    sync_handoff_in(0, T);
#endif
#endif
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
    }
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    if (std::FILE* sf = state_hash_file()) {   // debug only (STRATA_STATE_HASH_FILE)
        cs_->wait();
        const uint64_t gf = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                            (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        std::vector<char> hb(std::max<uint64_t>(gf * 4, 1u << 20));
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cs_->memcpy(hb.data(), ss.gdn_state + (size_t) i * gf, gf * 4).wait();
            if (const char* dp = std::getenv("STRATA_STATE_DUMP"); dp != nullptr && windows == 0 && i < 4) {   // raw state of the first GDN layers
                const std::string fn = std::string(dp) + "_gdn" + std::to_string(ss.gdn_ord0 + i) + ".bin";
                if (std::FILE* df = std::fopen(fn.c_str(), "wb")) { std::fwrite(hb.data(), 1, gf * 4, df); std::fclose(df); }
            }
            std::fprintf(sf, "%lld gdn %lld %016llx\n", (long long) windows, (long long) (ss.gdn_ord0 + i),
                         (unsigned long long) layer_hash_fnv(hb.data(), gf * 4));
        }
        const int64_t pages = (pos0 + 3) / 4;
        for (int64_t i = 0; i < ss.qsa_alloc; ++i) {
            const QsaState& q = ss.qsa_states[i];
            if (!q.kv_int8 || q.k_q == nullptr) continue;
            const size_t kb = (size_t) pages * g.n_head_kv * 4 * g.head_dim;
            uint64_t h = 1469598103934665603ull;
            auto mix = [&](const void* dev, size_t bytes) {
                if (bytes > hb.size()) hb.resize(bytes);
                cs_->memcpy(hb.data(), dev, bytes).wait();
                h ^= layer_hash_fnv(hb.data(), bytes); h *= 1099511628211ull;
            };
            mix(q.k_q, kb); mix(q.v_q, kb); mix(q.k_scale, kb / 64 * 2); mix(q.v_scale, kb / 64 * 2);
            std::fprintf(sf, "%lld qsa %lld %016llx\n", (long long) windows, (long long) (ss.qsa_ord0 + i), (unsigned long long) h);
        }
        std::fflush(sf);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (expert_usage_counts_d_)
        cs_->memset(expert_usage_counts_d_, 0, expert_usage_counts_h_.size() * sizeof(uint32_t));
    trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    VDBG("staged; launching\n");
    static Clock::time_point t_prev_end;   // SYCL port timing: where does a round's wall clock go?
    const Clock::time_point t_launch = Clock::now();
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    {   // SYCL port: on an Arc A750 the first window after other GPU work (a prefill, the previous request) never
        // started when it was launched behind that work still in flight on another queue (no GPU breadcrumb, 20 s
        // timeout, the engine dies). Letting the other queues drain before every window removes it (9 of 9 three-request runs pass; before, almost all
        // failed; the gap rule alone (=2) did not help, so it is the windows after each other, not only the first). The cost is
        // the overlap of a window with the previous commit's tail.  STRATA_WINDOW_SYNC=1 always drains, =0 never, =2 the gap rule; the default is 1 on an i915 card, an Alchemist card and an integrated GPU, 0 elsewhere.
        // #2194: the same never-starting first window on an Arc A770 under xe (main thread in this function's stepped
        // serve, queue::wait, no xe reset) - an Alchemist card, whatever its driver. Reproduced on the A750 with
        // STRATA_WINDOW_SYNC=0 (stepped, --resident-experts, IQ3_XXS): 1 of 6 runs hung there (same stack), against 0 of 11
        // with the drain. So the default drain is per GPU generation now: every Alchemist card (i915 or xe), as before
        // every i915 card; Battlemage and the others are unchanged (0).
        // An integrated GPU (the Arc 140T on xe, 2026-10-12) has the same hang: with 0 the first window after the prompt
        // never rang (10 of 10 requests stalled, cache all-resident or mirrored); with 1, 10 of 10 decode at 11.5-17.2 tok/s
        // mirrored and 12.0-17.4 all-resident (0.1.40: 11.2-16.9 mirrored, same boot), so it is 1 there too.
        static const bool igpu = [] {
            try { return dpct::get_current_device().get_info<sycl::info::device::host_unified_memory>(); }
            catch (...) { return false; }
        }();
        static const char* wv = std::getenv("STRATA_WINDOW_SYNC");
        static const int wmode = wv ? std::atoi(wv)
                                    : ((intel_i915_gpu() || strata::intel_gpu_gen(cs_->get_device()) == strata::IntelGpuGen::Alchemist || igpu) ? 1 : 0);
        const bool first_or_gap = t_prev_end.time_since_epoch().count() == 0 || (t_launch - t_prev_end) > std::chrono::milliseconds(20);
        if (wmode == 1 || (wmode == 2 && first_or_gap)) dpct::get_current_device().queues_wait_and_throw();
    }
    // STRATA_VERIFY_STEPPED (Arc A-series): the doorbell window runs as segments with the CPU experts served at the
    // queue boundaries between them (no mid-kernel host signalling); the all-resident graph (and #7869 device-planned
    // STRATA_VERIFY_NO_HOST host-mirror windows, which skip the host loop below) get their PLE rows and initial flag
    // raised here before launch.
#ifdef STRATA_Q4_LITE
    const bool w4_stream_run = !ar_on() && w4_stream_active_ && strata::kernels::qwen4_xe2_w4_stream_ready(cs_);
    const bool stepped_run = g_stepped && !ar_on() && !w4_stream_run && !verify_eager_on() && !seg_[T].empty();
    const bool stepped_ar = g_stepped && (ar_on() || w4_stream_run) && !(g_test_stall > 0 && windows + 1 == g_test_stall);
#else
    const bool stepped_run = g_stepped && !ar_on() && !verify_eager_on() && !seg_[T].empty();
    const bool stepped_ar = g_stepped && ar_on() && !(g_test_stall > 0 && windows + 1 == g_test_stall);
#endif
    static const bool nh_pre = [] { const char* v = std::getenv("STRATA_VERIFY_NO_HOST"); return v && *v && std::strcmp(v, "0") != 0; }();
    if (stepped_ar || (nh_pre && device_plan_ && !stepped_run && !ar_on())) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    dpct::err0 le = 0;
    if (stepped_run) {
        if (remote_opt_) { err = "verify: STRATA_VERIFY_STEPPED does not serve --remote-expert-opt"; return false; }
        const int Gs = groups_[T] > 0 ? groups_[T] : 1;
        double st_wait = 0, st_pool = 0;
        std::vector<char> submitted(seg_[T].size(), 0);
        // one serve: segment i drained (the ring's payload is in mapped memory); run the pool - on a helper thread
        // when `nxt` is a split segment, which is submitted as soon as the pool publishes its plan (flag A) - then
        // raise flags B and M before the following segment is submitted
        auto serve = [&](int64_t l, int grp, size_t nxt) -> bool {
            const Clock::time_point a = Clock::now();
            cs_->wait();
            const Clock::time_point b = Clock::now();
            const uint32_t want = (uint32_t) ((l - lb_) * Gs + grp + 1);
            if (*(volatile uint32_t*) h_seq_ < want) {
                err = "verify (stepped): layer " + std::to_string(l) + " did not ring after its queue drained (seq " +
                      std::to_string(*(volatile uint32_t*) h_seq_) + ", want " + std::to_string(want) + ")";
                return false;
            }
            cur_layer_ = want - 1;
            set_plan_slot(grp);
            const int tb = grp == 0 ? 0 : (T + 1) / 2, n = (Gs == 2 ? (grp == 0 ? (T + 1) / 2 : T) : T) - tb;
            auto run_pool = [&]() {
                if (pool != nullptr)
                    pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                         h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
            };
            auto empty_plan = [&]() {   // the pool did not publish a plan: an empty one
                sink_.counts[0] = 0; sink_.counts[1] = 0; sink_.counts[2] = 0;
                sink_.start[0] = 0; sink_.start2[0] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile uint32_t*) h_flagA_ = want;
            };
            // segment nxt ends at a split point: it is the plan copy + VRAM groups, whose only host wait is flag A
            const bool split = nxt < seg_kind_[T].size() && seg_kind_[T][nxt] == 0;
            static const bool pipe = [] { const char* e = std::getenv("STRATA_VERIFY_PIPE"); return !(e && e[0] == '0'); }();
            if (pipe && split) {
                try {
                    bool seg_submitted = false;
                    std::function<void()> on_pub = [&]() {
                        cs_->ext_oneapi_graph(*seg_[T][nxt]);   // flag A is up: GPU starts VRAM hits while CPU pool runs misses
                        submitted[nxt] = 1;
                        seg_submitted = true;
                    };
                    g_stepped_on_publish = &on_pub;
                    try {
                        run_pool();
                    } catch (...) {
                        g_stepped_on_publish = nullptr;
                        throw;
                    }
                    g_stepped_on_publish = nullptr;
                    if (!seg_submitted) {
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        if (*(volatile uint32_t*) h_flagA_ != want) empty_plan();
                        cs_->ext_oneapi_graph(*seg_[T][nxt]);
                        submitted[nxt] = 1;
                    }
                } catch (const std::exception& e) { err = std::string("verify: pipelined serve: ") + e.what(); return false; }
            } else {
                run_pool();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (*(volatile uint32_t*) h_flagA_ != want) empty_plan();
            }
            if (sink_.counts[2] != 0) copy_->wait();   // fetch_dma's copies and its flag-B host task
            std::atomic_thread_fence(std::memory_order_seq_cst);
            raise_flag(h_flagB_, want);
            if (want == 1 && do_ple) {   // layer 1's pre copies h_ple_ after layer 0's wait on the M flag
                const Clock::time_point tp = Clock::now();
                if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
                ms_host += ms_since(tp);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *(volatile uint32_t*) h_flag_ = want;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            st_wait += std::chrono::duration<double, std::milli>(b - a).count();
            st_pool += ms_since(b);
            return true;
        };
        try {
            for (size_t i = 0; i < seg_[T].size() && le == 0; ++i) {
                const bool has_entry = i < seg_at_[T].size();
                if (!submitted[i]) cs_->ext_oneapi_graph(*seg_[T][i]);   // (a split segment: its serve submitted it)
                if (has_entry && seg_kind_[T][i] == 1 && !serve(seg_at_[T][i].first, seg_at_[T][i].second, i + 1)) {
                    if (err.empty()) err = "verify: stepped serve failed";
                    le = 1;
                }
            }
        } catch (const std::exception& e) { err = std::string("verify (stepped): ") + e.what(); le = 1; }
        ms_wait += st_wait;
        ms_pool += st_pool;
        if (le != 0) return false;
    } else {
        // expert parallelism: the peer's graph first - its first wait is for this card's layer 0
        if (ep_on() && !verify_eager_on()) ep_q_->ext_oneapi_graph(*ep_exec_[T]);
        le = verify_eager_on()
                 ? (record_window(T, cs_, err) ? 0 : 1)   // SYCL port: eager replay of the window body
                 : DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*(ar_off_ ? exec_nr_[T] : exec_[T])));
    }
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != 0) {
        err =
            std::string("verify: launch: ") + dpct::get_error_string_dummy(le);
        return false;
    }
    (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
    VDBG("launched\n");
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // SYCL port: with every routed expert resident the GPU takes its own plan (`device_plan_`) and skips every
    // host flag, so the host has nothing to do per layer - and on this platform a kernel's writes to host-mapped
    // memory are not reliably visible while the graph runs (measured: the ring is seen late or not at all),
    // so waiting on them per layer fails. STRATA_VERIFY_NO_HOST=1 waits for the whole window instead. Only for
    // an all-resident cache: a missed expert would leave the GPU waiting for a plan that never comes.
    static const bool no_host = [] { const char* v = std::getenv("STRATA_VERIFY_NO_HOST"); return v && *v && std::strcmp(v, "0") != 0; }();
    const int64_t steps = (le_ - lb_) * G;
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    if (stepped_run || stepped_ar) {
        // the stepped window already served every layer (or the all-resident one had its flag before launch)
#ifdef STRATA_Q4_LITE
    } else if ((ar_on() || w4_stream_run) && !test_stall) {
#else
    } else if (ar_on() && !test_stall) {
#endif
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else
    // #8104: NO_HOST stands the host down only where the device plan stands in for it; a start with every expert in VRAM has none, so its
    // doorbell graph (a shrink or a swap took experts out) is answered here
    for (int64_t k = 0; strata::host_serves_window(all_resident_, ar_off_, device_plan_, no_host, false) && k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                // SYCL port fix: cudaStreamQuery's answer (0 finished, 1 still running) was lost in the migration
                // (DPCT_CHECK_ERROR of ext_oneapi_empty() is always 0), so ANY wait over 2 ms was reported as
                // "graph finished". Layers whose GPU time exceeds 2 ms (host-mirrored experts read over PCIe) failed that way.
                const dpct::err0 q = cs_->ext_oneapi_empty() ? 0 : 1;
                if (q != 1 && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) +
                          " never rang (" +
                          /*
                          DPCT1009: SYCL reports errors using exceptions and
                          does not use error codes. Please replace the
                          "get_error_string_dummy(...)" with a real
                          error-handling function.
                          */
                          (q == 0
                               ? std::string("graph finished")
                               : std::string(dpct::get_error_string_dummy(q))) +
                          ")";
                    return false;
                }
            }
            if (now - a > strata_ring_timeout()) {
                // #267: the caller ends the engine; no spin kernel may outlive it
                trace_ev("TIMEOUT", k, l, (int64_t) !cs_->ext_oneapi_empty());   // SYCL port: 1 = still running
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        // the ring can arrive before its payload (elementwise.hpp): the pool must read a whole one
        if (!strata::kernels::doorbell_wait_payload(h_seq_, h_x_ + (size_t) tb * g.n_embd, (int64_t) n * g.n_embd,
                                                    h_ids_ + (size_t) tb * ss.k, h_w_ + (size_t) tb * ss.k,
                                                    (int64_t) n * ss.k, want)) {
            err = "verify: layer " + std::to_string(l) + " rang but its payload never arrived whole";
            return false;
        }
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        test_pool_delay(windows, k);
        wpool_ms_ = std::max(wpool_ms_, ms_since(b));
        if (wait_failed(pos0, T, G, true, err)) return false;   // #5160: the GPU went on without this step: give the window up
        if (std::FILE* lf = layer_hash_file()) {   // debug only (STRATA_LAYER_HASH_FILE)
            std::fprintf(lf, "%lld %lld %d %016llx %016llx %016llx %016llx\n", (long long) windows, (long long) l, n,
                         (unsigned long long) layer_hash_fnv(h_x_ + (size_t) tb * g.n_embd, (size_t) n * g.n_embd * 4),
                         (unsigned long long) layer_hash_fnv(h_ids_ + (size_t) tb * ss.k, (size_t) n * ss.k * 4),
                         (unsigned long long) layer_hash_fnv(h_w_ + (size_t) tb * ss.k, (size_t) n * ss.k * 4),
                         (unsigned long long) layer_hash_fnv(h_ymiss_ + (size_t) tb * ss.k * g.n_embd, (size_t) n * ss.k * g.n_embd * 4));
            std::fflush(lf);
        }
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process.  The wait itself stays a blocking sync (a polling wait cost decode upstream).
    trace_ev("SYNC", -1, -1, 0);
    std::string wait_err;
    const dpct::err0 se = queue_wait_diag(cs_, device_, "window sync", &wait_err);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    const Clock::time_point t_done = Clock::now();
    if (std::getenv("STRATA_VERIFY_DEBUG") != nullptr) {
        std::fprintf(stderr, "verify dbg: T=%d window: since previous window %.1f ms, staging %.1f ms, gpu %.1f ms\n", T,
                     t_prev_end.time_since_epoch().count() ? std::chrono::duration<double, std::milli>(t0 - t_prev_end).count() : 0.0,
                     std::chrono::duration<double, std::milli>(t_launch - t0).count(),
                     std::chrono::duration<double, std::milli>(t_done - t_launch).count());
    }
    t_prev_end = t_done;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (se != 0) {
        if (strata::device_is_lost()) released_.store(true);
        err = std::string("verify: ") + (!wait_err.empty() ? wait_err : std::string(dpct::get_error_string_dummy(se)));
        return false;
    }
    if (wait_failed(pos0, T, G, false, err)) return false;   // #5160: a wait ran out: the window's tokens are not used
#ifdef STRATA_Q4_LITE
    if (w4_stream_run) {
        strata::kernels::qwen4_xe2_w4_stream_note_step(T, cs_);
    }
#endif
    if (expert_usage_counts_d_) {
        if (!expert_usage_counter_ || expert_usage_counter_->size() != expert_usage_counts_h_.size())
            throw std::runtime_error("mirror adaptive expert usage is unbound");
        cs_->memcpy(expert_usage_counts_h_.data(), expert_usage_counts_d_,
                    expert_usage_counts_h_.size() * sizeof(uint32_t)).wait_and_throw();
        uint64_t total = 0;
        for (uint32_t count : expert_usage_counts_h_) total += count;
        if (total != (uint64_t)(le_ - lb_) * (uint64_t)T * (uint64_t)ss.k)
            throw std::runtime_error("mirror adaptive route histogram coverage mismatch");
        // Match the CPU usage counter's scalar increment order.
        static const bool presence = [] { const char* e=std::getenv("STRATA_SYCL_ADAPT_WINDOW_PRESENCE"); return e && e[0]=='1'; }();
        for (size_t i = 0; i < expert_usage_counts_h_.size(); ++i) {
            const uint32_t count=presence ? (expert_usage_counts_h_[i]>0 ? 1u : 0u) : expert_usage_counts_h_[i];
            for (uint32_t n=0;n<count;++n) (*expert_usage_counter_)[i] += 1.f;
        }
    }
#ifdef STRATA_SYCL_WORKLOAD_TRACE
    if (auto found = routing_audits.find(this); found != routing_audits.end()) {
        auto& audit = *found->second;
        const int64_t capx = (int64_t)max_t_ * ss.k;
        const int64_t ptr_off = ((4 + capx + 1 + 2 * capx) + 1) & ~1ll;
        const auto& layout = strata::kernels::cpu::expert_layout();
        if (!layout.native) throw std::runtime_error("routing audit requires native expert layout");
        for (int64_t layer = lb_; layer < le_; ++layer) for (int group = 0; group < G; ++group) {
            const int32_t* data = audit.slot(layer, group);
            const int32_t* starts = data + 4;
            const int32_t* dst = starts + capx + 1;
            const int32_t* tok = dst + capx;
            const auto* pointers = reinterpret_cast<const unsigned long long*>(data + ptr_off);
            const int n = gte[group] - gtb[group], expected = n * (int)ss.k;
            if (data[0] < 0 || data[0] > expected || data[1] != expected || data[2] != 0 || starts[0] != 0 || starts[data[0]] != expected)
                throw std::runtime_error("routing audit: incomplete resident plan");
            const auto& format = layout.fmt[(size_t)layer];
            std::vector<bool> seen((size_t)expected, false);
            std::fprintf(audit.output, "{\"kind\":\"expert_plan\",\"raw_ns\":%lld,\"position\":%lld,\"T\":%d,\"layer\":%lld,\"group\":%d,\"rows\":%d,\"GU_type\":%d,\"down_type\":%d,\"n_embd\":%lld,\"n_ff\":%lld,\"gu_row_bytes\":%llu,\"down_row_bytes\":%llu,\"groups\":%d,\"entries\":%d,\"pcie_plan_groups\":%d,\"plans\":[",
                (long long)strata::workload_trace::trace_ns(), (long long)pos0, T, (long long)layer, group, n,
                format.gu_type, format.d_type, (long long)format.n_embd, (long long)format.n_ff,
                (unsigned long long)format.gu_row, (unsigned long long)format.d_row, data[0], data[1], data[2]);
            for (int index = 0; index < data[0]; ++index) {
                const int begin = starts[index], end = starts[index + 1];
                if (begin < 0 || end <= begin || end > expected || end - begin > n)
                    throw std::runtime_error("routing audit: invalid group range");
                const auto allocation = sycl::get_pointer_type(reinterpret_cast<const void*>(pointers[index]), cs_->get_context());
                const char* residency = allocation == sycl::usm::alloc::device ? "device" : allocation == sycl::usm::alloc::host ? "host" : allocation == sycl::usm::alloc::shared ? "shared" : "unknown";
                std::fprintf(audit.output, "%s{\"count\":%d,\"allocation\":\"%s\",\"pointer\":%llu,\"dst\":[", index ? "," : "", end - begin, residency, pointers[index]);
                for (int e = begin; e < end; ++e) {
                    if (dst[e] < 0 || dst[e] >= expected || seen[(size_t)dst[e]] || tok[e] < 0 || tok[e] >= T)
                        throw std::runtime_error("routing audit: invalid entry mapping");
                    seen[(size_t)dst[e]] = true;
                    std::fprintf(audit.output, "%s%d", e == begin ? "" : ",", dst[e]);
                }
                std::fprintf(audit.output, "],\"tok\":[");
                for (int e = begin; e < end; ++e) std::fprintf(audit.output, "%s%d", e == begin ? "" : ",", tok[e]);
                std::fprintf(audit.output, "]}");
            }
            if (std::find(seen.begin(), seen.end(), false) != seen.end()) throw std::runtime_error("routing audit: missing entry");
            std::fprintf(audit.output, "]}\n");
        }
        std::fflush(audit.output);
    }
#endif
    if (no_host && std::getenv("STRATA_VERIFY_DEBUG") != nullptr) {   // SYCL port: what the window left behind
        const int Gd = groups_[T] > 0 ? groups_[T] : 1;
        std::vector<uint32_t> sk((size_t) Gd, 0);
        std::vector<int32_t> id0((size_t) ss.k, 0);
        std::vector<int32_t> res0((size_t) 16, 0);
        cs_->memcpy(sk.data(), skip_, sk.size() * 4).wait();
        cs_->memcpy(id0.data(), ids_, id0.size() * 4).wait();
        cs_->memcpy(res0.data(), hits_.d_res, res0.size() * 4).wait();
        std::fprintf(stderr, "verify dbg: window T=%d: host seq=%u (expected %lld), skip[]=", T, *(volatile uint32_t*) h_seq_,
                     (long long) ((le_ - lb_) * Gd));
        for (int i = 0; i < Gd; ++i) std::fprintf(stderr, " %u", sk[(size_t) i]);
        std::vector<float> w0((size_t) ss.k, 0.f);
        cs_->memcpy(w0.data(), w_, w0.size() * 4).wait();
        std::fprintf(stderr, "; layer-0 weights:");
        for (size_t i = 0; i < w0.size(); ++i) std::fprintf(stderr, " %.3g", w0[i]);
        std::fprintf(stderr, "; layer-0 ids:");
        for (size_t i = 0; i < id0.size(); ++i) std::fprintf(stderr, " %d", id0[i]);
        std::fprintf(stderr, "; d_res[0..15]:");
        for (size_t i = 0; i < res0.size(); ++i) std::fprintf(stderr, " %d", res0[i]);
        std::fprintf(stderr, "; out[0..3]: %d %d %d %d\n", ((volatile int32_t*) h_out_)[0], ((volatile int32_t*) h_out_)[1],
                     ((volatile int32_t*) h_out_)[2], ((volatile int32_t*) h_out_)[3]);
        auto stat = [&](const char* what, const float* dev, size_t n) {   // token 0's vector: where do the zeros begin?
            std::vector<float> v(n, 0.f);
            cs_->memcpy(v.data(), dev, n * 4).wait();
            double sum = 0, mx = 0; size_t nonfinite = 0;
            for (float x : v) { if (!std::isfinite(x)) { ++nonfinite; continue; } sum += std::fabs(x); mx = std::max(mx, (double) std::fabs(x)); }
            std::fprintf(stderr, "verify dbg:   %-8s n=%zu mean|.|=%.4g max|.|=%.4g nonfinite=%zu first4=%g %g %g %g\n", what, n,
                         sum / (double) n, mx, nonfinite, v[0], v[1], v[2], v[3]);
        };
        if (dbgR_) {
            const size_t N = (size_t) g.n_embd;
            std::vector<float> r((size_t) g.n_layers * N), m((size_t) g.n_layers * N);
            cs_->memcpy(r.data(), dbgR_, r.size() * 4).wait();
            cs_->memcpy(m.data(), dbgM_, m.size() * 4).wait();
            for (int64_t l = 0; l < g.n_layers; ++l) {
                double sr = 0, sm = 0; size_t nr = 0, nm = 0;
                for (size_t i = 0; i < N; ++i) {
                    const float x = r[(size_t) l * N + i], y = m[(size_t) l * N + i];
                    if (std::isfinite(x)) sr += std::fabs(x); else ++nr;
                    if (std::isfinite(y)) sm += std::fabs(y); else ++nm;
                }
                std::fprintf(stderr, "verify dbg:   layer %2lld %s  R mean|.|=%.4g nonfinite=%zu   mixed mean|.|=%.4g nonfinite=%zu\n",
                             (long long) l, is_qsa_layer(g, l) ? "QSA" : "GDN", sr / N, nr, sm / N, nm);
            }
        }
        {   // the device plan of the last layer group and the MoE parts it produced (token 0)
            std::vector<int32_t> pc(4, 0);
            cs_->memcpy(pc.data(), plan_, 16).wait();
            std::fprintf(stderr, "verify dbg:   plan (last layer, grp 0): groups=%d entries=%d pcie=%d\n", pc[0], pc[1], pc[2]);
        }
        stat("parts_", parts_, (size_t) ss.k * g.n_embd);
        stat("hit_out_", hit_out_, (size_t) ss.k * g.n_embd);
        stat("shared_", shared_, (size_t) g.n_embd);
        stat("emb_", emb_, (size_t) g.n_embd);
        stat("ple_", ple_, (size_t) g.n_embd);
        stat("R_", R_, (size_t) g.n_embd);
        stat("mixed_", mixed_, (size_t) g.n_embd);
    }
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    if (ep_on() && !ep_check(err)) return false;
#ifdef STRATA_Q4_LITE
    // Mirror the reader's decision. A full buffer spills the accepted
    // prefix before staging fresh proposals. A single row commits itself.
    if (gdn_history_ && (T == 1 || gdn_kept_ + T > kGdnDeferredR)) gdn_kept_ = 0;
#endif
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        std::string copy_err;
        const dpct::err0 ce = queue_wait_diag(copy_, device_, "window copy sync", &copy_err);
        copy_used_ = false; // no host function of this window may raise flag B in the next one
        if (ce != 0) {
            if (strata::device_is_lost()) released_.store(true);
            err = std::string("verify: ") + (!copy_err.empty() ? copy_err : std::string(dpct::get_error_string_dummy(ce)));
            return false;
        }
    }
    strata::kprof::window_end("decode");   // STRATA_KPROF=1 (with STRATA_VERIFY_EAGER=1): this window's per-kernel times
    if (prof_on_ && G == 1) {   // the window's GPU stage stamps
        collect_profile();
        if (verify_eager_on())   // SYCL port: the stage table per window, host-clocked
            std::fprintf(stderr, "verify stages T=%d (ms/window):%s\n", T, profile_report().c_str());
        else {
            // SYCL port: the same table from the GPU's own clock, averaged over N windows, so a decode can be
            // attributed without the eager mode's drain per stamp (which measures host gaps, not kernel time).
            // STRATA_VERIFY_PROFILE=1 STRATA_VERIFY_PROFILE_EVERY=32.
            static const long long every = [] {
                const char* e = std::getenv("STRATA_VERIFY_PROFILE_EVERY");
                return e ? std::atoll(e) : 0LL;
            }();
            if (every > 0 && prof_windows_ >= every) {
                std::fprintf(stderr, "verify stages T=%d (ms/window over %lld, GPU clock):%s\n", T,
                             (long long) prof_windows_, profile_report().c_str());
                std::fflush(stderr);
            }
        }
    }
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
#ifdef STRATA_Q4_LITE
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        sync_handoff_out(0, T);
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
#ifdef STRATA_Q4_LITE
        sync_handoff_out(0, T);
#endif
#endif
        ++windows;
#ifdef STRATA_Q4_LITE
        static const bool pstat_on = [] {
            const char* v = std::getenv("STRATA_BATCH_TELEMETRY");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        if (pstat_on && next_ != nullptr) {
            const Clock::time_point t_s0_end = Clock::now();
            const Clock::time_point t_s1_start = t_s0_end;
            const bool ok_next = next_->run(T, tokens, pos0, pool, next_user_, out, err);
            const Clock::time_point t_s1_end = Clock::now();
            static strata::core::StageInFlightSampler s_single_pstat(2, true);
            if (lb_ == 0) {
                s_single_pstat.launch(0, t0);
                s_single_pstat.complete(0, t_s0_end);
                s_single_pstat.launch(1, t_s1_start);
                s_single_pstat.complete(1, t_s1_end);
                if (const auto sample = s_single_pstat.sample(t_s1_end, false)) {
                    std::printf("PSTAT %zu %lld", sample->in_flight_us.size(), (long long) sample->elapsed_us);
                    for (const int64_t busy : sample->in_flight_us) std::printf(" %lld", (long long) busy);
                    std::printf("\n");
                    std::fflush(stdout);
                }
            }
            return ok_next;
        }
#endif
        return next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool w4_head_used = !strata::kernels::lora().covers(strata::kernels::LoraTarget::kHead) && !vhead_bp_ && head_ && head_->loaded() && g_ &&
        strata::kernels::qwen4_xe2_w4_head_ready(head_->type(), head_->weights(), (int) n_vocab_, (int) g_->n_embd, T, cs_);
#ifdef STRATA_Q4_LITE
    if ((T <= 8 && filtered_q6_[T]) ||
        (((vhead_bp_ && vhead_bp_->ready()) || w4_head_used) &&
         std::getenv("STRATA_LOGITS_DUMP") == nullptr && std::getenv("STRATA_DBG_NAN") == nullptr)) {
#else
    if (((vhead_bp_ && vhead_bp_->ready()) || w4_head_used) &&
        std::getenv("STRATA_LOGITS_DUMP") == nullptr && std::getenv("STRATA_DBG_NAN") == nullptr) {
#endif
        vhead_logits_stale_ = true;
        vhead_last_t_ = T;
    } else {
        vhead_logits_stale_ = false;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr)) {
        materialize_vhead_logits();
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        std::string samp_err;
        if (queue_wait_diag(cs_, device_, "head sampling sync", &samp_err) != 0) { // m_out_ is the mapped h_out_: synced, it is readable
            if (strata::device_is_lost()) released_.store(true);
            err = !samp_err.empty() ? ("verify: " + samp_err) : std::string("verify: the head sampling failed");
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    // STRATA_LOGITS_DUMP=<path> (debug tap, off by default; src/core/verify.cpp's, for the gate-2 judge of the Qwen4 shapes): the window's
    // logits as the sampler saw them, written AFTER the window (synchronised above).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is the window's first position.
    if (const char* logits_path = std::getenv("STRATA_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            dpct::get_in_order_queue().memcpy(h.data(), head_logits_, h.size() * sizeof(float)).wait();
            const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
            const int64_t hpos = pos0;
            std::fwrite(hdr, sizeof hdr, 1, lf);
            std::fwrite(&hpos, sizeof hpos, 1, lf);
            std::fwrite(h.data(), sizeof(float), h.size(), lf);
            std::fflush(lf);
        }
    }
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            dpct::get_in_order_queue()
                .memcpy(h.data(), head_logits_, h.size() * 4)
                .wait();
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("window run", device_, exc, released_, err);
    return false;
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    volatile long* f = (volatile long*) flag;
#if defined(_WIN32)
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void *ctx, const uint8_t *const *src, int n,
                         size_t bytes) try {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(v->h_flagB_, want); return; }
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = strata::core::dma_batch_mode();
    if (batch_mode == 0) {
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        for (int i = 0; i < n; ++i)
            v->copy_->memcpy(stage + (size_t)i * bytes, src[i], bytes);
    } else {
        const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (copied != 0) {
            /*
            DPCT1009: SYCL reports errors using exceptions and does not use
            error codes. Please replace the "get_error_string_dummy(...)" with a
            real error-handling function.
            */
            std::fprintf(stderr, "strata DMA: expert upload failed: %s\n",
                         dpct::get_error_string_dummy(copied));
            /*
            DPCT1001: The statement could not be removed.
            */
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->h_flagB_;
    fs.value = want;
  FlagSet* fsp = &fs;
  v->copy_->submit([&](sycl::handler &cgh) {
    cgh.host_task([=]() { raise_flag(fsp->flag, fsp->value); });
  });
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    _mm_sfence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
    if (auto* cb = g_stepped_on_publish) {
        g_stepped_on_publish = nullptr;
        (*cb)();
    }
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) try {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    materialize_vhead_logits();
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    cs_->memcpy(h.data(), head_logits_, h.size() * sizeof(float)).wait();
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
} catch (sycl::exception const& e) {
    err = std::string("window_logprobs: ") + e.what();
    return false;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

#ifdef STRATA_Q4_LITE
// Only single-session DFlash 2 can leave a recurrent update for the next
// window. Every layer and every window width must use the same fused reader.
// A missing panel, a diagnostic state reader or an allocation miss keeps the
// existing commit graph for the entire session.
void Verifier::prepare_qwen4_gdn(size_t reserve_bytes, bool single) {
    using namespace strata::kernels;
    if (gdn_history_ || gdn_single_ || (single ? tap_on_ : !tap_on_) ||
        !g_commit_async || !cs_ || !cs_->is_in_order() ||
        !qwen4_bmg::dense_gdn() || !qwen4_bmg::verify(cs_->get_device()) ||
        !strata::kqp_b70::enabled(cs_->get_device()) || !b70_wave2_enabled() ||
        !b60_mtp_q8_cache_requested() || !all_resident_ || !one_token_self_commit() ||
        split_ || ep_on() || next_ || g_qfuse() || self_commit_off_ || prof_on_ || !g_ ||
        lb_ != 0 || le_ != g_->n_layers || max_t_ > kGdnDeferredR || g_->n_embd != 2048 ||
        g_->ssm_value_dim != 4096 || g_->ssm_conv_channels != 8192 ||
        g_->ssm_k_heads != 16 || g_->ssm_v_heads != 32 || ss_->gdn_ord0 != 0 ||
        ss_->gdn_alloc < g_->n_gdn_layers() || reinterpret_cast<uintptr_t>(xq_) % 64 ||
        reinterpret_cast<uintptr_t>(h_L_) % alignof(sycl::float8)) return;
    for (const char* key : {"STRATA_COMMIT_BATCH", "STRATA_SYCL_GDN_STATE_COMMIT",
                            "STRATA_GDN_SPLIT", "STRATA_GDN_COMMIT_SPLIT", "STRATA_DBG_GDN",
                            "STRATA_VERIFY_DEBUG", "STRATA_STATE_HASH_FILE", "STRATA_PIPELINE_DUMP",
                            "STRATA_STATE_DUMP"})
        if (std::getenv(key)) return;
    for (int64_t l = 0; l < le_; ++l) {
        if (is_qsa_layer(*g_, l)) continue;
        const auto* w = LayerView(*wt_, l).get("ssm_out.weight");
        if (!w || !w->native_data || w->native_type != 8) return;
        for (int n = 1; n <= (single ? 1 : max_t_); ++n) {
            size_t offset = 0;
            const auto* panel = b60_cached_mtp_q8_weight(w->native_data, 2048, 4096, n,
                int(dpct::get_device_id(cs_->get_device())), &offset);
            if (!panel || offset != qwen4_output::code_bytes ||
                reinterpret_cast<uintptr_t>(panel) % alignof(uint32_t)) return;
        }
    }
    if (single) {
        // A single-row step commits in place and never needs a replay buffer.
        gdn_single_ = true;
        std::fprintf(stderr, "strata verify: Qwen4 tiled GDN state for single-row decode\n");
        return;
    }
    const size_t records = size_t(g_->n_gdn_layers()) * 32;
    const size_t keep = std::max(reserve_bytes, size_t{512} << 20);
    if (device_free_bytes() <= keep + records * sizeof(GdnDeferredHead)) return;
    try {
        gdn_history_ = sycl::malloc_device<GdnDeferredHead>(records, *cs_);
    } catch (const std::bad_alloc&) {
        return;
    } catch (const sycl::exception& e) {
        if (e.code() != sycl::errc::memory_allocation) throw;
    }
    if (gdn_history_)
        std::fprintf(stderr, "strata verify: Qwen4 deferred GDN state, %d rows (%.2f MiB)\n",
                     kGdnDeferredR, double(records * sizeof(GdnDeferredHead)) / (1 << 20));
}

#endif
bool Verifier::commit(int n_keep, std::string &err) try {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && one_token_self_commit() && !self_commit_off_) {
        // a one-token window has advanced the state itself (record_window): no commit graph
        strata::kernels::qwen4_xe2_w3_gdn_note_commit(last_pos0_ + n_keep);
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const dpct::err0 le = sycl_no_graph_on()
            ? (record_commit(cs_, err) ? 0 : 1)
            : DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*commit_exec_));
        strata::kernels::qwen4_xe2_w3_gdn_note_commit(last_pos0_ + n_keep);
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (le != 0) {
          err = std::string("verify: commit launch: ") +
                dpct::get_error_string_dummy(le);
          return false;
        }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        if (!g_commit_async || next_ != nullptr) {
            const dpct::err0 se = DPCT_CHECK_ERROR(cs_->wait());
            /*
            DPCT1009: SYCL reports errors using exceptions and does not use
            error codes. Please replace the "get_error_string_dummy(...)" with a
            real error-handling function.
            */
            /*
            DPCT1001: The statement could not be removed.
            */
            /*
            DPCT1000: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (se != 0) {
              err = std::string("verify: commit: ") +
                    dpct::get_error_string_dummy(se);
              return false;
            }
        } else {
            /*
            DPCT1024: The original code returned the error code that was
            further consumed by the program logic. This original code was
            replaced with 0. You may need to rewrite the program logic consuming
            the error code.
            */
            const dpct::err0 re =
                DPCT_CHECK_ERROR(dpct::sync_barrier(commit_done_, cs_));
            /*
            DPCT1009: SYCL reports errors using exceptions and does not use
            error codes. Please replace the "get_error_string_dummy(...)" with a
            real error-handling function.
            */
            /*
            DPCT1001: The statement could not be removed.
            */
            /*
            DPCT1000: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (re != 0) {
              err = std::string("verify: commit event: ") +
                    dpct::get_error_string_dummy(re);
              return false;
            }
            (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
            commit_pending_ = true;
        }
#ifdef STRATA_Q4_LITE
        if (gdn_history_) gdn_kept_ += n_keep;
#endif
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("commit", device_, exc, released_, err);
    return false;
}

bool Verifier::wait_commit(std::string &err) try {
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        commit_done_->wait_and_throw();
#ifdef STRATA_Q4_LITE
    }
    if (gdn_tiled_) {
        const OnDevice on_device(device_);
        const int64_t stride = g_->ssm_state_size * g_->ssm_v_heads * g_->ssm_state_size +
                               g_->ssm_conv_channels * (g_->ssm_d_conv - 1);
        kernels::gdn_qwen4_finish(ss_->gdn_state, stride, gdn_history_, int(g_->n_gdn_layers()), gdn_kept_, cs_);
        cs_->wait_and_throw();
        gdn_kept_ = 0;
        gdn_tiled_ = false;
#endif
    }
    return next_ == nullptr || next_->wait_commit(err);
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("wait_commit", device_, exc, released_, err);
    return false;
}

// SYCL port: capture every window graph now (one per window size) instead of on first use, so the first request
// does not pay for them (a 2,400-node graph takes tens of ms to finalize on this backend).
// When built with W=64/128, cap eager solo warming at kVerifyNarrowT (8); larger solo sizes capture lazily.
bool Verifier::warm(std::string &err) {
    const int warm_max = std::min(max_t_, strata::kernels::kVerifyNarrowT);
    for (int T = 1; T <= warm_max; ++T)
        if (!capture(T, err)) return false;
    return true;
}

// ================================ BATCH WINDOWS (see init_slots) ================================

int Verifier::b70_bucket_for(int S, int max_t) {
    static constexpr int kBuckets[] = {1, 2, 4, 8, 16, 32, 64, 128};
    for (int b : kBuckets)
        if (b >= S) return std::min(b, max_t);
    return max_t;
}

bool Verifier::init_slots(const std::vector<SessionState *> &slots,
                          std::string &err) try {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (DPCT_CHECK_ERROR(
            d = (void *)sycl::malloc_device(
                a + (uint64_t)S * std::max<int64_t>(nQ, 1) * TS * 4,
                dpct::get_in_order_queue())) != 0) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_tail_.assign(slots.size(), {});

    // STRATA_KQP_B70=1: populate device-side indirect slot tables for zero-recapture bucketed batch graphs.
    bool indirect_ok = strata::kqp_b70::enabled(cs_->get_device()) &&
                       !ep_on() && lb_ == 0 && le_ == g_->n_layers;
    if (indirect_ok && ss_->ple.ready() && ple_stage()) {
        indirect_ok = strata::kernels::ple_native_bf16_enabled() &&
                      strata::kernels::ple_native_postops_enabled() &&
                      ss_->ple.w.value_bf16 != nullptr &&
                      (ss_->ple.w.key_bf16 != nullptr || ss_->ple.w.key_native_data != nullptr);
    }
    for (size_t si = 0; indirect_ok && si < slots.size(); ++si) {
        const SessionState& sx = *slots[si];
        if (sx.gdn_state == nullptr) { indirect_ok = false; break; }
        if (ss_->ple.ready() && ple_stage() && sx.ple_hist == nullptr) { indirect_ok = false; break; }
        for (int64_t qi = 0; qi < nQ; ++qi) {
            const auto& qst = sx.qsa_states[(size_t) qi];
            if (qst.kv_mode == 1 || qst.host.present() || !qst.kv_int8 || qst.kv_q4 || qst.kv_hybrid) {
                indirect_ok = false;
                break;
            }
        }
    }
    if (indirect_ok) {
        std::vector<float*> h_gdn(slots.size(), nullptr);
        std::vector<float*> h_ple(slots.size(), nullptr);
        std::vector<strata::kernels::SyclQsaSlotDesc> h_qsa(slots.size() * (size_t) std::max<int64_t>(nQ, 1));
        for (size_t si = 0; si < slots.size(); ++si) {
            const SessionState& sx = *slots[si];
            h_gdn[si] = sx.gdn_state;
            h_ple[si] = sx.ple_hist;
            for (int64_t qi = 0; qi < nQ; ++qi) {
                const auto& qst = sx.qsa_states[(size_t) qi];
                auto& dst = h_qsa[si * (size_t) nQ + (size_t) qi];
                dst.pools = qsa_attn_pools(qst);
                dst.k_q = qst.k_q;
                dst.v_q = qst.v_q;
                dst.k_scale = qst.k_scale;
                dst.v_scale = qst.v_scale;
                dst.k_pool = qst.k_pool;
                dst.v_pool = qst.v_pool;
                dst.k_q4 = qst.k_q4;
                dst.v_q4 = qst.v_q4;
                dst.page_table = qst.page_table;
                dst.idx_tail = qst.idx_tail;
                dst.idx_dead = qst.idx_dead;
                dst.idx_pooled = qst.idx_pooled;
                dst.idx_block_pos = qst.idx_block_pos;
                dst.max_cells = (int32_t) qst.max_cells;
                dst.kv_kind = qst.kv_int8 ? 1 : 0;
            }
        }
        auto q = dpct::get_in_order_queue();
        slot_gdn_d_ = sycl::malloc_device<float*>(slots.size(), q);
        slot_ple_d_ = sycl::malloc_device<float*>(slots.size(), q);
        slot_qsa_d_ = sycl::malloc_device<strata::kernels::SyclQsaSlotDesc>(h_qsa.size(), q);
        d_brow_ = sycl::malloc_device<int32_t>((size_t) max_t_, q);
        d_gslot_ = sycl::malloc_device<int32_t>((size_t) max_t_, q);
        d_gfirst_ = sycl::malloc_device<int32_t>((size_t) max_t_, q);
        d_gntok_ = sycl::malloc_device<int32_t>((size_t) max_t_, q);
        d_ngrp_ = sycl::malloc_device<int32_t>(4, q);
        const bool meta_ok = slot_gdn_d_ && slot_ple_d_ && slot_qsa_d_ &&
                             d_brow_ && d_gslot_ && d_gfirst_ && d_gntok_ && d_ngrp_ &&
                             mapped((size_t) max_t_ * 4 + 16, (void**) &h_brow_, (void**) &m_brow_) &&
                             mapped((size_t) max_t_ * 4 + 16, (void**) &h_gslot_, (void**) &m_gslot_) &&
                             mapped((size_t) max_t_ * 4 + 16, (void**) &h_gfirst_, (void**) &m_gfirst_) &&
                             mapped((size_t) max_t_ * 4 + 16, (void**) &h_gntok_, (void**) &m_gntok_) &&
                             mapped(16, (void**) &h_ngrp_, (void**) &m_ngrp_);
        if (meta_ok) {
            q.memcpy(slot_gdn_d_, h_gdn.data(), h_gdn.size() * sizeof(float*)).wait();
            q.memcpy(slot_ple_d_, h_ple.data(), h_ple.size() * sizeof(float*)).wait();
            q.memcpy(slot_qsa_d_, h_qsa.data(), h_qsa.size() * sizeof(strata::kernels::SyclQsaSlotDesc)).wait();
            b70_indirect_batch_ = true;
        }
    }

    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld), max_t=%d%s)\n",
                 (long long) S, (long long) lb_, (long long) le_, max_t_,
                 b70_indirect_batch_ ? ", kqp-b70 indirect bucketed graphs" : "");
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::capture_batch(const int *rows, int S, int hbase,
                             std::string &err) try {
    dpct::experimental::command_graph_exec_ptr &ex =
        exec_bm_[bkey(rows, S, hbase)];
    if (ex != nullptr) return true;
    if (ep_on() && ar_off_) {
        err = "verify: expert parallel: an expert is on neither card (a prompt loan, a shrink or a swap)";
        return false;
    }
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin batch capture failed";
        return false;
    }
    // expert parallelism: as capture() - the peer's half of the batch window is a graph of its own, per row layout
    if (ep_on() && DPCT_CHECK_ERROR(dpct::experimental::begin_recording(ep_q_)) != 0) {
        err = "verify: expert parallel: begin batch capture on the peer failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce =
        DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    dpct::experimental::command_graph_ptr graph1 = nullptr;
    const dpct::err0 ce1 = ep_on() ? DPCT_CHECK_ERROR(dpct::experimental::end_recording(ep_q_, &graph1)) : 0;
    if (ok && ce == 0 && ce1 == 0 && graph1 != nullptr) {
        ep_exec_bm_[bkey(rows, S, hbase)] = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(graph1->finalize());
    }
    if (graph1) delete graph1;
    if (ce1 != 0) {
        if (graph) delete (graph);
        err = "verify: expert parallel: end batch capture on the peer failed";
        return false;
    }
    if (!ok || ce != 0) {
        if (graph) delete (graph);
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        err = !ok ? rerr
                  : std::string("verify: end batch capture: ") +
                        dpct::get_error_string_dummy(ce);
        return false;
    }
    const dpct::err0 ie = DPCT_CHECK_ERROR(
        ex = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(
            graph->finalize()));
    delete (graph);
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (ie != 0) {
      err = std::string("verify: batch instantiate: ") +
            dpct::get_error_string_dummy(ie);
      return false;
    }
    /*
    DPCT1007: Migration of cudaGraphUpload is not supported.
    */
    // no cudaGraphUpload on SYCL: a finalized command_graph is already resident
    cs_->wait();
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::capture_commit_batch(const int *rows, int S, int hbase,
                                    std::string &err) try {
    dpct::experimental::command_graph_exec_ptr &cex =
        commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                static const bool gdn_groups_on = [] {   // STRATA_BATCH_GDN_GROUPS=1: the one-row groups in one launch
                    const char* e = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return e != nullptr && std::atoi(e) != 0;
                }();
                const bool use_gdn_groups = gdn_groups_on ||
                                            strata::kqp_b70::subfeature(cs_->get_device(), "STRATA_BATCH_GDN_GROUPS");
                bool one_row = S <= 8;
                for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
                GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    if (use_gdn_groups && one_row) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce =
        DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    if (!ok) {
        if (graph) delete (graph);
        return false;
    }
    if (ce != 0 ||
        DPCT_CHECK_ERROR(
            cex = new sycl::ext::oneapi::experimental::command_graph<
                sycl::ext::oneapi::experimental::graph_state::executable>(
                graph->finalize())) != 0) {
        if (graph) delete (graph);
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        err = std::string("verify: batch commit capture: ") +
              dpct::get_error_string_dummy(ce);
        return false;
    }
    delete (graph);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::capture_batch_b70(int B, bool self_commit, std::string &err) try {
    const int key = (B << 1) | (ar_on() ? 0 : 1);
    auto &map = self_commit ? exec_b70_plain_ : exec_b70_spec_;
    dpct::experimental::command_graph_exec_ptr &ex = map[key];
    if (ex != nullptr) return true;
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin b70 bucket batch capture failed";
        return false;
    }
    batch_rec_ = true;
    b70_batch_self_commit_ = self_commit;
    row_base_ = 0;
    for (int t = 0; t < B; ++t) brow_[t] = 0;
    std::string rerr;
    const bool ok = record_window(B, cs_, rerr);
    batch_rec_ = false;
    b70_batch_self_commit_ = false;
    row_base_ = 0;
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce = DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    if (!ok || ce != 0) {
        if (graph) delete graph;
        err = !ok ? rerr : std::string("verify: end b70 bucket batch capture: ") + dpct::get_error_string_dummy(ce);
        return false;
    }
    const dpct::err0 ie = DPCT_CHECK_ERROR(
        ex = new sycl::ext::oneapi::experimental::command_graph<
            sycl::ext::oneapi::experimental::graph_state::executable>(graph->finalize()));
    delete graph;
    if (ie != 0) {
        err = std::string("verify: b70 bucket batch instantiate: ") + dpct::get_error_string_dummy(ie);
        return false;
    }
    cs_->wait();
    std::fprintf(stderr, "strata verify: captured kqp-b70 indirect batch graph (bucket B=%d, %s, %s)\n",
                 B, self_commit ? "self-commit" : "spec-verify", ar_on() ? "all-resident" : "doorbell");
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("capture_batch_b70", device_, exc, released_, err);
    return false;
}

bool Verifier::capture_commit_b70(int B, std::string &err) try {
    dpct::experimental::command_graph_exec_ptr &cex = commit_b70_spec_[B];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t conv_off = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const SyclBatchMeta meta{d_brow_, d_gslot_, d_gfirst_, d_gntok_, d_ngrp_};
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
        err = "verify: begin b70 bucket commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commitb_, m_commitb_, (int64_t) slots_.size() * CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                const int64_t gdn_off = (gdn_index - ss_->gdn_ord0) * (int64_t) gdn_floats;
                gdn_conv_commit_batch_indirect(slot_gdn_d_, gdn_off, conv_off, meta, B,
                                               qkv_L_ + (size_t) gdn_index * MT * C, (int) C,
                                               commitb_, CB, cs_);
                gdn_step_norm_batch_indirect(slot_gdn_d_, gdn_off, meta, B,
                                             h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                             gate_L_ + (size_t) gdn_index * MT * HV,
                                             beta_L_ + (size_t) gdn_index * MT * HV,
                                             z_, (const float*) wnm->data, EPS, y_dummy_,
                                             (int) g.ssm_k_heads, (int) HV, false, true,
                                             commitb_, CB, cs_);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                qsa_tail_copy_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qsa_index, (int) nQ,
                                             meta, B, tail_snap_b_, TS, true, cs_);
                qsa_indexer_append_batch_indirect(slot_qsa_d_, (int) slots_.size(), (int) qsa_index, (int) nQ,
                                                  meta, B, idx_raw_L_ + (size_t) qsa_index * MT * ID,
                                                  nullptr, 0, commitb_, CB, true, (const float*) wikn->data,
                                                  EPS, s, rope_scaling(), cs_);
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage()) {
            ple_hist_commit_batch_indirect(slot_ple_d_, meta, B, hist_snap_, HS, commitb_, CB, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("verify b70 bucket commit: ") + e.what();
        ok = false;
    }
    dpct::experimental::command_graph_ptr graph = nullptr;
    const dpct::err0 ce = DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs_, &graph));
    if (!ok) {
        if (graph) delete graph;
        return false;
    }
    if (ce != 0 ||
        DPCT_CHECK_ERROR(
            cex = new sycl::ext::oneapi::experimental::command_graph<
                sycl::ext::oneapi::experimental::graph_state::executable>(graph->finalize())) != 0) {
        if (graph) delete graph;
        err = std::string("verify: b70 bucket commit capture: ") + dpct::get_error_string_dummy(ce);
        return false;
    }
    delete graph;
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("capture_commit_b70", device_, exc, released_, err);
    return false;
}

bool Verifier::stage_batch(const int *rows, int S, int hbase,
                           const int32_t *tokens, const int64_t *pos,
                           std::string &err) try {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyMaxT rows (a stage that hands rows on or takes them)  (port of 48f2c47d)
    if (const char* why = strata::core::batch_rows_error(rows, S, pos, (int) slots_.size(), max_t_, hbase,
                                                         next_ != nullptr || lb_ > 0, kVerifyMaxT)) {
        err = why;
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        SessionState& sx = *slots_[(size_t) rows[t]];
        if (pos[t] < 0 || pos[t] + 1 > sx.max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
        if (sx.shared_kv && !shared_kv_prepare_write(sx, pos[t], 1, (void*) cs_, err)) return false;
    }
    refresh_ar();
    const bool use_b70_ind = b70_indirect_batch_ && hbase == 0;
    int B = S;
    bool one_row_per_slot = true;
    for (int t = 1; t < S; ++t)
        if (rows[t] == rows[t - 1]) { one_row_per_slot = false; break; }
    if (use_b70_ind) {
        B = ar_on() ? b70_bucket_for(S, max_t_) : S;
        if (!capture_batch_b70(B, one_row_per_slot, err)) return false;
        if (!one_row_per_slot && !capture_commit_b70(B, err)) return false;
    } else {
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.
    if (batch_graph_limit_ > 0) {
        const auto key = bkey(rows, S, hbase);
        if (exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_) {
            if (DPCT_CHECK_ERROR(cs_->wait()) != 0) {
                err = "verify: synchronizing before batch graph eviction failed";
                return false;
            }
            auto old = exec_bm_.begin();
            uint64_t oldest = UINT64_MAX;
            for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
                const auto u = bm_used_.find(it->first);
                const uint64_t t = u == bm_used_.end() ? 0 : u->second;
                if (t < oldest) { oldest = t; old = it; }
            }
            const auto old_key = old->first;
            if (old->second) delete (old->second);
            exec_bm_.erase(old);
            auto ep_old = ep_exec_bm_.find(old_key);
            if (ep_old != ep_exec_bm_.end()) {
                if (ep_q_ != nullptr) ep_q_->wait();
                delete ep_old->second;
                ep_exec_bm_.erase(ep_old);
            }
            bm_used_.erase(old_key);
            auto commit_old = commit_bm_.find(old_key);
            if (commit_old != commit_bm_.end()) {
                if (commit_old->second) delete (commit_old->second);
                commit_bm_.erase(commit_old);
            }
        }
        bm_used_[key] = ++bm_tick_;
    }
    if (!capture_batch(rows, S, hbase, err) || !capture_commit_batch(rows, S, hbase, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        h_tok_pos_[t] = (int32_t) pos[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (use_b70_ind) {
        for (int t = S; t < B; ++t) {
            h_tok_[t] = 0;
            h_tok_pos_[t] = 0;
            qsa_step_fill(h_step_ + t * kStepCount, 0, s);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = 0;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = 0;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = 0;
        }
        for (int t = 0; t < S; ++t) h_brow_[t] = rows[t];
        for (int t = S; t < B; ++t) h_brow_[t] = -1;
        int ng = 0;
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            h_gslot_[ng] = rows[first];
            h_gfirst_[ng] = first;
            h_gntok_[ng] = t - first;
            ++ng;
        }
        for (int g2 = ng; g2 < B; ++g2) {
            h_gslot_[g2] = -1;
            h_gfirst_[g2] = 0;
            h_gntok_[g2] = 0;
        }
        *h_ngrp_ = ng;
        last_bucket_ = B;
        last_batch_self_commit_ = one_row_per_slot;
    } else {
        last_bucket_ = 0;
        last_batch_self_commit_ = false;
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
        if (use_b70_ind && B > S)
            std::memset(h_ple_ + (size_t) S * (size_t) g.n_embd, 0,
                        (size_t) (B - S) * (size_t) g.n_embd * sizeof(float));
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    for (int _i = 1; _i <= 8; ++_i) ((volatile uint32_t*) h_seq_)[_i] = 0;   /* + the payload tags/checksums */
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    wait_record_arm(h_wrec_, ++wepoch_);   // #5160: this window's wait record (the previous window has completed)
    wpool_ms_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int *rows, int S, const int32_t *tokens,
                             const int64_t *pos, PoolMultiFn pool, void *user,
                             int32_t *out, std::string &err) try {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    prof_S_ = S;
#ifdef STRATA_Q4_LITE
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    sync_handoff_in(0, S);
#else
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
#ifdef STRATA_Q4_LITE
    sync_handoff_in(0, S);
#endif
#endif
    dpct::err0 le = 0;
    if (b70_indirect_batch_) {
        const int key = (last_bucket_ << 1) | (ar_on() ? 0 : 1);
        auto &map = last_batch_self_commit_ ? exec_b70_plain_ : exec_b70_spec_;
        le = DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*map[key]));
    } else {
        if (ep_on()) ep_q_->ext_oneapi_graph(*ep_exec_bm_[bkey(rows, S, 0)]);   // the peer's half first, as run()
        le = DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*exec_bm_[bkey(rows, S, 0)]));
    }
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (le != 0) {
      err = std::string("verify: batch launch: ") +
            dpct::get_error_string_dummy(le);
      return false;
    }
    (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #8104: only while the zero-doorbell graph runs (stage_batch's refresh_ar picked the doorbell graph when a prompt's loan took experts
    // out of VRAM: that one is answered layer by layer below)
    if (!strata::host_serves_window(all_resident_, ar_off_, device_plan_, false, true)) {
        if (ss_->ple.ready() && ple_stage() && !b70_indirect_batch_) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
        }
        const dpct::err0 se = DPCT_CHECK_ERROR(cs_->wait());
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use error
        codes. Please replace the "get_error_string_dummy(...)" with a real
        error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (se != 0) {
          err =
              std::string("verify batch: ") + dpct::get_error_string_dummy(se);
          return false;
        }
        copy_->wait();
        if (wait_failed(pos[0], S, 1, false, err)) return false;   // #5160
        if (ep_on() && !ep_check(err)) return false;
        if (prof_on_) collect_profile();
        ++windows;
#ifdef STRATA_Q4_LITE
        if (le_ < g.n_layers) {
            sync_handoff_out(0, S);
#else
        if (le_ < g.n_layers) {
#ifdef STRATA_Q4_LITE
            sync_handoff_out(0, S);
#endif
#endif
            return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        }
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const dpct::err0 q = cs_->ext_oneapi_empty() ? 0 : 1;
                if (q != 1 && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) +
                          " never rang (" +
                          /*
                          DPCT1009: SYCL reports errors using exceptions and
                          does not use error codes. Please replace the
                          "get_error_string_dummy(...)" with a real
                          error-handling function.
                          */
                          (q == 0
                               ? std::string("graph finished")
                               : std::string(dpct::get_error_string_dummy(q))) +
                          ")";
                    return false;
                }
            }
            if (now - a > strata_ring_timeout()) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        test_pool_delay(windows, k);
        wpool_ms_ = std::max(wpool_ms_, ms_since(b));
        if (wait_failed(pos[0], S, 1, true, err)) return false;   // #5160
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const dpct::err0 se = DPCT_CHECK_ERROR(cs_->wait());
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (se != 0) {
      err = std::string("verify batch: ") + dpct::get_error_string_dummy(se);
      return false;
    }
    copy_->wait();
    if (wait_failed(pos[0], S, 1, false, err)) return false;   // #5160
    if (prof_on_) collect_profile();
    ++windows;
#ifdef STRATA_Q4_LITE
    if (le_ < g.n_layers) {
        sync_handoff_out(0, S);
#else
    if (le_ < g.n_layers) {
#ifdef STRATA_Q4_LITE
        sync_handoff_out(0, S);
#endif
#endif
        return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    }
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    progress_at("decode");
    progress_beat();
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("batch window run", device_, exc, released_, err);
    return false;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int *keep, std::string &err) try {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    if (b70_indirect_batch_ && last_batch_self_commit_) {
        for (int t = 0; t < S; ++t) {
            if (keep[last_rows_[t]] != 1) {
                err = "verify: b70 self-commit batch requires keep == 1 per slot";
                return false;
            }
        }
        if (ple_stage())
            for (int t = 0; t < S; ++t) {
                SessionState& sx = *slots_[(size_t) last_rows_[t]];
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[t];
            }
        ms_commit += ms_since(t0);
        return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
    }
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const dpct::err0 le = b70_indirect_batch_
        ? DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*commit_b70_spec_[last_bucket_]))
        : DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*commit_bm_[bkey(last_rows_, S, row_base_)]));
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (le != 0) {
      err = std::string("verify: batch commit launch: ") +
            dpct::get_error_string_dummy(le);
      return false;
    }
    const dpct::err0 se = DPCT_CHECK_ERROR(cs_->wait());
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (se != 0) {
      err = std::string("verify: batch commit: ") +
            dpct::get_error_string_dummy(se);
      return false;
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

Verifier::HeadDemand Verifier::classify_batch_head_demand(int S) const {
    int n_sampled = 0;
    for (int t = 0; t < S; ++t) {
        const strata::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp.penalty_last_n > 0 &&
                         (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if (!((sp.greedy || sp.temperature <= 0.0f) && !pen)) ++n_sampled;
    }
    if (n_sampled == 0) return HeadDemand::GreedyOnly;
    if (n_sampled == S) return HeadDemand::AllSampled;
    return HeadDemand::Mixed;
}

bool Verifier::sample_rows(int S, std::string &err) try {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    if (strata::kqp_b70::enabled(cs_->get_device())) {
        // Track A1 + §3.6 (STRATA_KQP_B70=1): early head output demand classification and zero-wait batched
        // penalty-history staging in persistent pinned host memory (one async H2D copy per window, zero waits in loop).
        const HeadDemand demand = classify_batch_head_demand(S);
        if (demand == HeadDemand::GreedyOnly) {
            ++head_demand_greedy_;
            return true;   // all rows keep the window's argmax token untouched; zero allocs, zero sync
        }
        if (demand == HeadDemand::AllSampled) ++head_demand_sampled_;
        else ++head_demand_mixed_;
        materialize_vhead_logits();

        int row_hlen[strata::kernels::kVerifyMaxT] = {};
        size_t row_off[strata::kernels::kVerifyMaxT] = {};
        size_t total_need = 0;
        int distinct_hlens[strata::kernels::kVerifyMaxT] = {};
        int n_distinct = 0;
        for (int t = 0; t < S; ++t) {
            const strata::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
            const bool pen = sp.penalty_last_n > 0 &&
                             (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            if (!pen) continue;
            const int hl = std::min(sp.penalty_last_n, kSlotHistMax);
            row_hlen[t] = hl;
            row_off[t] = total_need;
            total_need += (size_t) hl;
            bool seen = false;
            for (int i = 0; i < n_distinct; ++i)
                if (distinct_hlens[i] == hl) { seen = true; break; }
            if (!seen) distinct_hlens[n_distinct++] = hl;
        }
        if (total_need > 0) {
            const OnDevice on_hist(device_);
            if (slot_hist_h_cap_ < total_need) {
                if (slot_hist_h_ != nullptr) sycl::free(slot_hist_h_, *cs_);
                slot_hist_h_ = sycl::malloc_host<int32_t>(total_need, *cs_);
                if (slot_hist_h_ == nullptr) {
                    slot_hist_h_cap_ = 0;
                    err = "verify batch: the pinned penalty-history allocation failed";
                    return false;
                }
                slot_hist_h_cap_ = total_need;
            }
            if (slot_hist_cap_ < total_need) {
                if (slot_hist_d_ != nullptr) sycl::free(slot_hist_d_, *cs_);
                slot_hist_d_ = sycl::malloc_device<int32_t>(total_need, *cs_);
                if (slot_hist_d_ == nullptr) {
                    slot_hist_cap_ = 0;
                    err = "verify batch: the penalty-history allocation failed";
                    return false;
                }
                slot_hist_cap_ = total_need;
            }
            std::vector<const int32_t*> tails(slots_.size(), nullptr);
            std::vector<int64_t> n_tails(slots_.size(), 0);
            for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) {
                tails[b] = slot_tail_[b].data();
                n_tails[b] = (int64_t) slot_tail_[b].size();
            }
            if (n_distinct == 1 && total_need == (size_t) S * (size_t) distinct_hlens[0]) {
                // Common case: every row uses the same penalty window -> build directly into pinned buffer once.
                const int hl = distinct_hlens[0];
                std::fill(slot_hist_h_, slot_hist_h_ + total_need, -1);
                strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hl,
                                                   slot_hist_h_);
            } else {
                // Mixed penalty lengths or mixed penalized/unpenalized rows: build once per distinct hlen and pack.
                std::vector<int32_t> tmp;
                for (int d = 0; d < n_distinct; ++d) {
                    const int hl = distinct_hlens[d];
                    tmp.assign((size_t) S * (size_t) hl, -1);
                    strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hl,
                                                       tmp.data());
                    for (int t = 0; t < S; ++t) {
                        if (row_hlen[t] == hl)
                            std::memcpy(slot_hist_h_ + row_off[t], tmp.data() + (size_t) t * (size_t) hl,
                                        (size_t) hl * sizeof(int32_t));
                    }
                }
            }
            // Single asynchronous H2D copy for the entire window (in-order queue orders all sample_tokens after it).
            cs_->memcpy(slot_hist_d_, slot_hist_h_, total_need * sizeof(int32_t));
        }
        bool any = false;
        for (int t = 0; t < S; ++t) {
            strata::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
            const int hlen = row_hlen[t];
            if ((sp.greedy || sp.temperature <= 0.0f) && hlen == 0) continue;
            sp.counter = (uint64_t) last_pos_b_[t];
            const int32_t* hist = hlen > 0 ? (slot_hist_d_ + row_off[t]) : nullptr;
            if (hlen == 0) sp.penalty_last_n = 0;
            strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist,
                                           hlen, sp, m_out_ + t, cs_);
            any = true;
        }
        if (any && DPCT_CHECK_ERROR(cs_->wait()) != 0) {
            err = "verify batch: the row sampling failed";
            return false;
        }
        return true;
    }
    bool any = false;
    std::vector<int32_t> hrows;
    std::vector<const int32_t*> tails(slots_.size(), nullptr);
    std::vector<int64_t> n_tails(slots_.size(), 0);
    for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) { tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size(); }
    for (int t = 0; t < S; ++t) {
        strata::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if ((sp.greedy || sp.temperature <= 0.0f) && !pen) continue;   // a plain greedy slot keeps the window's argmax token untouched
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        const int32_t* hist = nullptr;
        int hlen = 0;
        if (pen) {
            // the slot's reply tail plus its tokens in this window up to row t (slot_penalty_rows), staged on the device like a solo window's
            hlen = std::min(sp.penalty_last_n, kSlotHistMax);
            const size_t need = (size_t) S * (size_t) hlen;
            hrows.assign(need, -1);
            strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hlen, hrows.data());
            const OnDevice on_hist(device_);
            if (slot_hist_cap_ < need) {
                if (slot_hist_d_ != nullptr) sycl::free(slot_hist_d_, *cs_);
                slot_hist_d_ = sycl::malloc_device<int32_t>(need, *cs_);
                if (slot_hist_d_ == nullptr) { slot_hist_cap_ = 0; err = "verify batch: the penalty-history allocation failed"; return false; }
                slot_hist_cap_ = need;
            }
            cs_->memcpy(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t)).wait();   // (waited: the host rows are rebuilt for the next row)
            hist = slot_hist_d_ + (size_t) t * (size_t) hlen;
        } else {
            sp.penalty_last_n = 0;
        }
        strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hlen, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && DPCT_CHECK_ERROR(cs_->wait()) != 0) {
      err = "verify batch: the row sampling failed"; return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Verifier::batch_launch(int base, int S, const int32_t *tokens,
                            const int64_t *pos, std::string &err) try {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
#ifdef STRATA_Q4_LITE
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    sync_handoff_in(base, S);
    b_hbase_ = base;
    b_hrows_ = S;
#else
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
#ifdef STRATA_Q4_LITE
    sync_handoff_in(base, S);
    b_hbase_ = base;
    b_hrows_ = S;
#endif
#endif
    if (ep_on()) ep_q_->ext_oneapi_graph(*ep_exec_bm_[bkey(rows, S, base)]);   // the peer's half first, as run()
    dpct::err0 le = DPCT_CHECK_ERROR(
        (cs_)->ext_oneapi_graph(*exec_bm_[bkey(rows, S, base)]));
    if (le == 0) le = DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*commit_bm_[bkey(
        rows, S, base)])); // right behind it: every row is kept
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (le != 0) {
      err = std::string("verify: batch launch: ") +
            dpct::get_error_string_dummy(le);
      return false;
    }
    (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_running_ = true;
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    b_last_ = Clock::now();
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int Verifier::batch_poll(PoolMultiFn pool, void *user, std::string &err) try {
    if (!b_running_) return 1;
    const OnDevice on_device(device_);
    volatile uint32_t* const seq = h_seq_;
    const int S = last_t_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // so the poll is just "has the graph finished" - except the PLE flag, which the graph's first wait reads and
    // only the host can raise (the same raise run_slot_rows makes).
    const bool host_serves = strata::host_serves_window(all_resident_, ar_off_, device_plan_, false, true);   // #8104, as run_slot_rows
    if (!host_serves && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        *h_flag_ = 1;
    }
    while (host_serves && b_k_ < b_steps_) {
        const uint32_t want = (uint32_t) (b_k_ + 1);
        if (*seq < want) {
            const auto now = Clock::now();
            if (now - b_last_ > std::chrono::milliseconds(2)) {
                const dpct::err0 q = cs_->ext_oneapi_empty() ? 0 : 1;
                if (q != 1 && *seq < want) {
                    err = "verify batch: layer " + std::to_string(lb_ + b_k_) +
                          " never rang (" +
                          /*
                          DPCT1009: SYCL reports errors using exceptions and
                          does not use error codes. Please replace the
                          "get_error_string_dummy(...)" with a real
                          error-handling function.
                          */
                          (q == 0
                               ? std::string("graph finished")
                               : std::string(dpct::get_error_string_dummy(q))) +
                          ")";
                    b_running_ = false;
                    return -1;
                }
                if (now - b_last_ > strata_ring_timeout()) {
                    err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) + released_note(release_gpu_waits(5000));
                    b_running_ = false;
                    return -1;
                }
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + b_k_);
        test_pool_delay(windows, b_k_);
        wpool_ms_ = std::max(wpool_ms_, ms_since(b));
        if (wait_failed(last_pos_b_[0], S, 1, true, err)) { b_running_ = false; return -1; }   // #5160
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        b_last_ = Clock::now();
        ++b_k_;
    }
    const dpct::err0 q = cs_->ext_oneapi_empty() ? 0 : 1;
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1002: Special case error handling if-stmt was detected. You may need
    to rewrite this code.
    */
    if (q == 1) return 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (q != 0) {
      err = std::string("verify batch: ") + dpct::get_error_string_dummy(q);
      b_running_ = false;
      return -1;
    }
    const dpct::err0 qc = DPCT_CHECK_ERROR(
        ((copy_)->ext_oneapi_empty())); // no host function of this window may
                                        // raise flag B in the next
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1002: Special case error handling if-stmt was detected. You may need
    to rewrite this code.
    */
    if (qc == 1) return 0;
    if (wait_failed(last_pos_b_[0], S, 1, false, err)) { b_running_ = false; return -1; }   // #5160
    if (ep_on() && !ep_check(err)) { b_running_ = false; return -1; }
    if (prof_on_) collect_profile();
    if (last_stage()) {
        const bool w4_head_used = !strata::kernels::lora().covers(strata::kernels::LoraTarget::kHead) && !vhead_bp_ && head_ && head_->loaded() && g_ &&
            strata::kernels::qwen4_xe2_w4_head_ready(head_->type(), head_->weights(), (int) n_vocab_, (int) g_->n_embd, S, cs_);
        if (((vhead_bp_ && vhead_bp_->ready()) || w4_head_used) &&
            std::getenv("STRATA_LOGITS_DUMP") == nullptr && std::getenv("STRATA_DBG_NAN") == nullptr) {
            vhead_logits_stale_ = true;
            vhead_last_t_ = S;
        } else {
            vhead_logits_stale_ = false;
        }
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
#ifdef STRATA_Q4_LITE
    }
    if (!last_stage()) sync_handoff_out(b_hbase_, b_hrows_);
#else
    }
#ifdef STRATA_Q4_LITE
    if (!last_stage()) sync_handoff_out(b_hbase_, b_hrows_);
#endif
#endif
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Verifier::materialize_vhead_logits() const {
    if (!vhead_logits_stale_ || !head_ || !head_->loaded() || vhead_last_t_ <= 0 || !g_ || !cs_) return;
#ifdef STRATA_Q4_LITE
    if (greedy_head_ && vhead_last_t_ <= 8 && filtered_q6_[vhead_last_t_]) {
        const void* input = greedy_head_ + kernels::qwen4_greedy::saved_offset;
        strata::kernels::native_mmvq(head_->type(), head_->weights(), input, head_logits_,
                                     (int) g_->n_embd, (int) n_vocab_, vhead_last_t_, cs_);
        vhead_logits_stale_ = false;
        return;
    }
#endif
    if (!vhead_bp_ &&
        strata::kernels::qwen4_xe2_w4_head_ready(head_->type(), head_->weights(), (int) n_vocab_, (int) g_->n_embd, vhead_last_t_, cs_) &&
        strata::kernels::qwen4_xe2_w4_try_head_logits(head_mixed_, vhead_last_t_, head_logits_, cs_)) {
        vhead_logits_stale_ = false;
        return;
    }
    strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_, head_logits_,
                                 (int) g_->n_embd, (int) n_vocab_, vhead_last_t_, cs_);
    vhead_logits_stale_ = false;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    try {
        materialize_vhead_logits();
        cs_->memcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float)).wait();
    } catch (sycl::exception const&) {
        return false;
    }
    return true;
}

// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](dpct::event_ptr e) {
        try {
    if (e == nullptr) return "none";
        const dpct::err0 q = dpct::sycl_event_query(e);
        return q == 0 ? "done" : q == 1 ? "PENDING" : "error";
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string &err) try {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const int cap_max = std::min(max_t_, strata::kernels::kVerifyNarrowT);
    for (int T = 1; T <= cap_max; ++T)
        if (!capture(T, err)) return false;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr &&
         DPCT_CHECK_ERROR(ev_done_ = new sycl::event()) != 0) ||
        (ev_commit_ == nullptr &&
         DPCT_CHECK_ERROR(ev_commit_ = new sycl::event()) != 0)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        /*
        DPCT1048: The original value cudaHostAllocDefault is not meaningful in
        the migrated code and was removed or replaced with 0. You may need to
        check the migrated code.
        */
        DPCT_CHECK_ERROR(prof_pin_ = (unsigned long long *)sycl::malloc_host(
                             prof_h_.size() * 8, dpct::get_in_order_queue())) !=
            0) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
                               /*
                               DPCT1026: The call to cudaGetLastError was removed because this
                               functionality is redundant in SYCL.
                               */
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t *tokens, int64_t pos0,
                         std::string &err) try {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (ss.shared_kv && !shared_kv_prepare_write(ss, pos0, T, (void*) cs_, err)) return false;
    if (exec_[T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
#ifdef STRATA_Q4_LITE
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    sync_handoff_in(0, T);
#else
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
#ifdef STRATA_Q4_LITE
    sync_handoff_in(0, T);
#endif
#endif
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    const dpct::err0 le = DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*exec_[T]));
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be rewritten.
    */
    if (le != 0) {
      err = std::string("verify: launch: ") + dpct::get_error_string_dummy(le);
      return false;
    }
    /*
    DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While
    the origin API might be synchronous, it depends on the type of operand
    memory, so you may need to call wait() on event return by memcpy API to
    ensure synchronization behavior.
    */
    if (fl_prof_) cs_->memcpy(prof_pin_, prof_, prof_h_.size() * 8);
    /*
    DPCT1024: The original code returned the error code that was further
    consumed by the program logic. This original code was replaced with 0. You
    may need to rewrite the program logic consuming the error code.
    */
    if (DPCT_CHECK_ERROR(dpct::sync_barrier(ev_done_, cs_)) != 0) {
      err = "verify: event record failed"; return false;
    }
    (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty())); // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("pipelined launch", device_, exc, released_, err);
    return false;
}

int Verifier::service(PoolMultiFn pool, void *user, std::string &err) try {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        ms_host += ms_since(tp);
        return true;
    };
    static const bool nh_svc = [] { const char* v = std::getenv("STRATA_VERIFY_NO_HOST"); return v && *v && std::strcmp(v, "0") != 0; }();
    if (ar_on() || (nh_svc && device_plan_)) {   // zero-doorbell (per-window ar_on) or NO_HOST device-plan: gather PLE and raise flag 1
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const dpct::err0 q = dpct::sycl_event_query(ev_done_);
                if (q != 1 && *(volatile uint32_t *)h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) +
                          " never rang (" +
                          /*
                          DPCT1009: SYCL reports errors using exceptions and
                          does not use error codes. Please replace the
                          "get_error_string_dummy(...)" with a real
                          error-handling function.
                          */
                          (q == 0
                               ? std::string("graph finished")
                               : std::string(dpct::get_error_string_dummy(q))) +
                          ")";
                    return -1;
                }
                (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        // the ring can arrive before its payload (elementwise.hpp): the pool must read a whole one
        if (!strata::kernels::doorbell_wait_payload(h_seq_, h_x_ + (size_t) tb * g.n_embd, (int64_t) n * g.n_embd,
                                                    h_ids_ + (size_t) tb * ss.k, h_w_ + (size_t) tb * ss.k,
                                                    (int64_t) n * ss.k, want)) {
            err = "verify: layer " + std::to_string(l) + " rang but its payload never arrived whole";
            return -1;
        }
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        test_pool_delay(windows, fl_k_);
        wpool_ms_ = std::max(wpool_ms_, ms_since(b));
        if (wait_failed(last_pos0_, T, G, true, err)) { fl_active_ = false; return -1; }   // #5160
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("pipelined service", device_, exc, released_, err);
    return -1;
}

bool Verifier::done(std::string &err) try {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    dpct::err0 q;
    try {
        q = (dpct::err0) dpct::sycl_event_query(ev_done_);
    } catch (std::exception const &e) {
        // a dead or foreign event used to read as the bare word "error"
        err = std::string("verify: the window's completion event could not be queried on device ") +
              std::to_string(device_) + ": " + e.what();
        return false;
    }

    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (q == 1) {
        // SYCL's "not complete" is CUDA's cudaErrorNotReady: the window is still running, which is not an error.
        // The DPCT migration dropped that branch, so the first poll of every pipelined window failed with
        // "verify: error" and --pipeline-windows never ran on this backend.  Same body as the CUDA original.
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) {
            fl_flush_ms_ = now;
            (void)DPCT_CHECK_ERROR(cs_->ext_oneapi_empty());
        }
        if (now - fl_since_ms_ > 20000.0)   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        return false;
    }
    if (q != 0) {
      err = std::string("verify: ") + dpct::get_error_string_dummy(q);
      return false;
    }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (((copy_)->ext_oneapi_empty() ? 0 : 1) == 1) return false;
        copy_used_ = false;
    }
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("pipelined done", device_, exc, released_, err);
    return false;
}

bool Verifier::pl_finish(int32_t *out, std::string &err) try {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    {   // #5160: a wait of this window ran out: its tokens are not used
        const int Gp = groups_[fl_T_] > 0 ? groups_[fl_T_] : 1;
        if (wait_failed(last_pos0_, fl_T_, Gp, false, err)) return false;
    }
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
#ifdef STRATA_Q4_LITE
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) { sync_handoff_out(0, fl_T_); return true; }   // an earlier stage: the hand-off is written
#else
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
#ifdef STRATA_Q4_LITE
    if (le_ < g.n_layers) { sync_handoff_out(0, fl_T_); return true; }   // an earlier stage: the hand-off is written
#else
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
#endif
#endif
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool w4_head_used = !strata::kernels::lora().covers(strata::kernels::LoraTarget::kHead) && !vhead_bp_ && head_ && head_->loaded() && g_ &&
        strata::kernels::qwen4_xe2_w4_head_ready(head_->type(), head_->weights(), (int) n_vocab_, (int) g_->n_embd, T, cs_);
#ifdef STRATA_Q4_LITE
    if ((T <= 8 && filtered_q6_[T]) ||
        (((vhead_bp_ && vhead_bp_->ready()) || w4_head_used) &&
         std::getenv("STRATA_LOGITS_DUMP") == nullptr && std::getenv("STRATA_DBG_NAN") == nullptr)) {
#else
    if (((vhead_bp_ && vhead_bp_->ready()) || w4_head_used) &&
        std::getenv("STRATA_LOGITS_DUMP") == nullptr && std::getenv("STRATA_DBG_NAN") == nullptr) {
#endif
        vhead_logits_stale_ = true;
        vhead_last_t_ = T;
    } else {
        vhead_logits_stale_ = false;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        materialize_vhead_logits();
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        std::string samp_err;
        if (queue_wait_diag(cs_, device_, "pipelined head sampling sync", &samp_err) != 0) {
            if (strata::device_is_lost()) released_.store(true);
            err = !samp_err.empty() ? ("verify: " + samp_err) : std::string("verify: the head sampling failed");
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    progress_beat();
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("pipelined finish", device_, exc, released_, err);
    return false;
}

bool Verifier::pl_commit_async(int n_keep, std::string &err) try {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    // Debug: with a state dump requested, print what this commit is launched with, so a wrong count names
    // itself next to the verdict log (STRATA_PIPELINE_LOG).
    static const bool cdbg = std::getenv("STRATA_PIPELINE_DUMP") != nullptr;
    if (cdbg)
        std::fprintf(stderr, "strata commit: n_keep=%d T=%d pos0=%lld self_skip=%d\n", n_keep, (int) last_t_,
                     (long long) last_pos0_, (last_t_ == 1 && one_token_self_commit()) ? 1 : 0);
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        dpct::err0 q;
        while ((q = dpct::sycl_event_query(ev_commit_)) == 1) _mm_pause();
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (q != 0) {
          err =
              std::string("verify: commit: ") + dpct::get_error_string_dummy(q);
          return false;
        }
    }
    // A one-token window advanced the GDN state itself (record_window), so the serial path's commit() skips the
    // commit graph for it.  The pipelined path ran the graph anyway and advanced the state twice per
    // single-token window; the first decode window is always one token, so the two paths' GDN states were
    // equal after the prompt and different after that window (STRATA_PIPELINE_DUMP), and the tokens diverged
    // at the fourth.  With this skip the pipelined windows are token-identical to the serial path.
    if (last_t_ == 1 && one_token_self_commit() && !self_commit_off_) {
        h_commit_[0] = n_keep;
        h_commit_[1] = n_keep - 1;
        for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
        if (ple_stage())
            for (int t = 0; t < n_keep; ++t) {
                ss_->ple_prev[0] = ss_->ple_prev[1];
                ss_->ple_prev[1] = last_tokens_[t];
            }
        ms_commit += ms_since(t0);
        return true;
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const dpct::err0 le =
        DPCT_CHECK_ERROR((cs_)->ext_oneapi_graph(*commit_exec_));
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (le != 0) {
      err = std::string("verify: commit launch: ") +
            dpct::get_error_string_dummy(le);
      return false;
    }
    /*
    DPCT1024: The original code returned the error code that was further
    consumed by the program logic. This original code was replaced with 0. You
    may need to rewrite the program logic consuming the error code.
    */
    if (DPCT_CHECK_ERROR(dpct::sync_barrier(ev_commit_, cs_)) != 0) {
      err = "verify: event record failed"; return false;
    }
    (void)DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}
catch (sycl::exception const &exc) {
    record_verify_sycl_exception("pipelined commit", device_, exc, released_, err);
    return false;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

void Verifier::set_expert_usage_counter(std::vector<float>* usage) {
    if (!expert_usage_counts_d_ || !usage || usage->size() != expert_usage_counts_h_.size())
        throw std::invalid_argument("mirror adaptive expert usage shape mismatch");
    expert_usage_counter_ = usage;
}

#if defined(STRATA_Q4_LITE)
void Verifier::refresh_slot_offsets(const uint64_t* slot_off, int64_t n_slots) {
    hits_.slot_off = slot_off;
    hits_.n_slots = n_slots;
    if (cs_) cs_->wait_and_throw();
    if (slot_off != nullptr && n_slots > 0 && slot_off_d_ != nullptr) {
        dpct::get_in_order_queue()
            .memcpy(slot_off_d_, slot_off, (size_t) n_slots * sizeof(unsigned long long))
            .wait();
    }
    refresh_ar();
    if (ar_on() && !ep_on() && cs_ != nullptr && strata::kernels::qwen4_xe2_w3_moe_enabled(cs_)) {
        strata::kernels::qwen4_xe2_w3_refresh_moe_slots(h_res_, hits_.cache_base, hits_.slot_off, hits_.blob, cs_,
                                                        /*force=*/true);
    }
    if (w4_stream_active_ && h_res_ != nullptr && cs_ != nullptr) {
        strata::kernels::qwen4_xe2_w4_stream_refresh_slots(h_res_, hits_.cache_base, hits_.slot_off, hits_.blob, cs_,
                                                           /*force=*/true);
    }
}
#endif

}  // namespace strata::core
