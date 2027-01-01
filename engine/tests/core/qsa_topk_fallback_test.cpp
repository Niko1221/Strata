// STRATA_TOPK_SPLIT_AT when the optional split graph finds no VRAM. The real Verifier runs through init(), run() and
// prepare(); the CUDA runtime is wrapped at the link (split_lend_complement_test's pattern), so this needs no GPU.
// The model is one QSA layer with placeholder weights: this checks which graph is captured, kept, destroyed and
// launched. It cannot check what a graph computes: qsa_topk_graph_test does that on a device.
#include "strata/core/verify.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../../src/backends/cuda/runtime.hpp"
#endif

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct FakeCuda {
    uintptr_t next = 0x1000;             // handles: never dereferenced
    bool capturing = false;
    cudaError_t last = cudaSuccess;      // the thread's error slot: a failed call leaves its error until it is read
    int fail = 0;                        // fail this many of the next instantiations ...
    cudaError_t fail_with = cudaErrorMemoryAllocation;   // ... with this
    int refused = 0;
    std::set<cudaGraph_t> graphs;
    std::set<cudaGraphExec_t> live;
    std::vector<cudaGraphExec_t> made, destroyed, launched;
    std::string misuse;

    template <class H> H handle() { return reinterpret_cast<H>(next += 16); }
} fake;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

}  // namespace

// ---- the wrapped runtime: memory is ordinary memory, streams and events complete at once, launches do nothing
extern "C" {
cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {   // a 128-SM Ada card
    *v = a == cudaDevAttrComputeCapabilityMajor ? 8 : a == cudaDevAttrComputeCapabilityMinor ? 9
         : a == cudaDevAttrMultiProcessorCount ? 128 : 1;
    return cudaSuccess;
}
cudaError_t __wrap_cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
cudaError_t __wrap_cudaGetDeviceProperties(cudaDeviceProp* p, int) {   // the same card
    *p = {};
    p->major = 8;
    p->minor = 9;
    p->multiProcessorCount = 128;
    p->warpSize = 32;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsPerMultiProcessor = 1536;
    p->sharedMemPerBlock = 49152;
    p->sharedMemPerBlockOptin = p->sharedMemPerMultiprocessor = 101376;
    p->l2CacheSize = 72 << 20;
    p->totalGlobalMem = 24ull << 30;
    return cudaSuccess;
}
cudaError_t __wrap_cudaGetDeviceProperties_v2(cudaDeviceProp* p, int d) { return __wrap_cudaGetDeviceProperties(p, d); }   // its CUDA 12 name
cudaError_t __wrap_cudaGetLastError() { const cudaError_t e = fake.last; fake.last = cudaSuccess; return e; }
cudaError_t __wrap_cudaPeekAtLastError() { return fake.last; }

cudaError_t __wrap_cudaMemGetInfo(size_t* f, size_t* t) { *f = 1ull << 30; *t = 24ull << 30; return cudaSuccess; }
cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
    *p = std::calloc(1, n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) { return __wrap_cudaMalloc(p, n); }
cudaError_t __wrap_cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
cudaError_t __wrap_cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
cudaError_t __wrap_cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
cudaError_t __wrap_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }

cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = fake.handle<cudaStream_t>(); return cudaSuccess; }
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaEventCreate(cudaEvent_t* e) { *e = fake.handle<cudaEvent_t>(); return cudaSuccess; }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return __wrap_cudaEventCreate(e); }
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaGetSymbolAddress(void** p, const void*) { *p = fake.handle<void*>(); return cudaSuccess; }
cudaError_t __wrap_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }

cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    if (fake.capturing) fake.misuse = "a capture began inside another";
    fake.capturing = true;
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    if (!fake.capturing) fake.misuse = "a capture ended that had not begun";
    fake.capturing = false;
    fake.graphs.insert(*g = fake.handle<cudaGraph_t>());
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphDestroy(cudaGraph_t g) {
    if (!fake.graphs.erase(g)) fake.misuse = "a graph was destroyed twice";
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) {
    if (!fake.graphs.count(g)) fake.misuse = "a destroyed graph was instantiated";
    if (fake.fail > 0) {
        --fake.fail;
        ++fake.refused;
        *e = reinterpret_cast<cudaGraphExec_t>(uintptr_t{1});   // unspecified after a failure: must not be kept
        return fake.last = fake.fail_with;
    }
    *e = fake.handle<cudaGraphExec_t>();
    fake.live.insert(*e);
    fake.made.push_back(*e);
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphUpload(cudaGraphExec_t e, cudaStream_t) {
    if (!fake.live.count(e)) fake.misuse = "a graph that does not exist was uploaded";
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {
    if (!fake.live.count(e)) fake.misuse = "a graph that does not exist was launched";
    fake.launched.push_back(e);
    return cudaSuccess;
}
cudaError_t __wrap_cudaGraphExecDestroy(cudaGraphExec_t e) {
    if (!fake.live.erase(e)) fake.misuse = "a graph that does not exist was destroyed";
    fake.destroyed.push_back(e);
    return cudaSuccess;
}
}  // extern "C"

namespace {

namespace c = strata::core;
namespace k = strata::kernels;

constexpr int64_t kThreshold = 65536, kCells = 131072;
constexpr int64_t kShort = 100, kLong = 100000;

/// Device memory outside the verifier's own: distinct aligned addresses that only kernels would read or write.
template <class T> T* address(uintptr_t i) { return reinterpret_cast<T*>(i << 32); }

struct Rig {
    c::ModelGeometry g = c::kCompiledGeometry;
    c::WeightTable weights;
    c::QsaState state;
    c::SessionState session;
    c::VerifyHits hits;
    std::vector<int32_t> resident = std::vector<int32_t>(c::kCompiledGeometry.n_expert, 0);
    uint8_t* const device = address<uint8_t>(5);
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    strata::cuda_provider::DeviceProviders providers;
#endif
    c::Verifier ver;
    std::string err;

    c::WeightRef& weight(std::map<std::string, c::WeightRef>& table, const std::string& name, c::WeightKind kind) {
        c::WeightRef& w = table[name + ".weight"];
        w.data = device;
        w.kind = kind;
        return w;
    }

    explicit Rig(int max_t = 4) {
        fake = {};
        g.n_layers = 1;   // one QSA layer, its experts all in VRAM: the host has no layer to serve
        g.qsa_interval = 1;
        g.n_vocab = 64;
        auto& table = const_cast<std::map<std::string, c::WeightRef>&>(weights.all());
        for (const char* name : {"token_embd.weight", "output.weight"}) {   // a 4-bit K-quant's planes
            c::WeightRef& w = table[name];
            w.data = device;
            w.ne0 = g.n_embd;
            w.ne1 = g.n_vocab;
            w.code_bits = 4;
            w.group_elems = 32;
            w.act_kind = 1;
            w.codes_bytes = (uint64_t) (g.n_embd * g.n_vocab / 2);
            w.scales_bytes = (uint64_t) (g.n_embd / 32 * g.n_vocab) * sizeof(float);
            w.bytes = w.codes_bytes + w.scales_bytes;
        }
        for (const char* name : {"output_hc_down", "output_hc_up", "blk.0.hc_attn_down", "blk.0.hc_attn_up",
                                 "blk.0.hc_attn_inject", "blk.0.hc_ffn_down", "blk.0.hc_ffn_up", "blk.0.hc_ffn_inject",
                                 "blk.0.attn_gate", "blk.0.indexer.q_proj", "blk.0.indexer.k_proj", "blk.0.ffn_gate_inp",
                                 "blk.0.ffn_gate_inp_shexp"})
            weight(table, name, c::WeightKind::Bf16InF32);
        for (const char* name : {"output_hc_norm", "blk.0.hc_attn_norm", "blk.0.hc_ffn_norm", "blk.0.attn_q_norm",
                                 "blk.0.attn_k_norm", "blk.0.indexer.q_norm", "blk.0.indexer.k_norm"})
            weight(table, name, c::WeightKind::F32);
        for (const char* name : {"blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_output",
                                 "blk.0.ffn_gate_shexp", "blk.0.ffn_up_shexp", "blk.0.ffn_down_shexp"}) {
            c::WeightRef& w = weight(table, name, c::WeightKind::Verbatim);
            w.native_data = w.native_q8_1 = device;
            w.native_type = 8;   // Q8_0
        }
        c::block_buffers_init(g, address<void>(9), session.block);
        state.max_cells = kCells;
        state.k_pool = address<uint16_t>(6);
        state.v_pool = address<uint16_t>(7);
        state.page_table = address<int32_t>(8);
        state.idx_tail = address<float>(1);
        state.idx_dead = address<float>(2);
        state.idx_pooled = address<float>(3);
        state.idx_block_pos = address<int32_t>(4);
        session.max_cells = kCells;
        session.qsa_states = &state;
        session.k = g.n_expert_used;
        hits.d_res = hits.h_res = resident.data();
        hits.cache_base = device;
        hits.n_slots = hits.blob = 1;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
        check(providers.initialize(1, true, strata::cuda_provider::read_startup(), {}, CUDART_VERSION), "the card has a provider");
        ver.bind_providers(providers);
#endif
        if (!ver.init(weights, g, session, hits, nullptr, max_t, err)) {
            std::fprintf(stderr, "init: %s\n", err.c_str());
            std::exit(1);
        }
    }

    bool run(int T, int64_t pos0) {
        const int32_t tokens[8] = {};
        int32_t out[8] = {};
        err.clear();
        const bool ok = ver.run(T, tokens, pos0, nullptr, nullptr, out, err);
        check(fake.misuse.empty(), fake.misuse.c_str());
        check(!fake.capturing && fake.graphs.empty(), "every capture ended and its graph was destroyed");
        check(fake.last == cudaSuccess || fake.fail_with != cudaErrorMemoryAllocation,
              "running out of VRAM leaves no error pending for the next kernel launch to read");
        return ok;
    }

    /// The graph one window launched.
    cudaGraphExec_t window(int T, int64_t pos0) {
        const size_t before = fake.launched.size();
        if (!run(T, pos0)) {
            std::fprintf(stderr, "run(T=%d, pos0=%lld): %s\n", T, (long long) pos0, err.c_str());
            std::exit(1);
        }
        check(fake.launched.size() == before + 1, "a window launches one graph");
        return fake.launched.back();
    }
};

bool alive(cudaGraphExec_t e) { return fake.live.count(e) != 0; }

// The setup itself: with VRAM for both, each side of the threshold keeps a graph of its own.
void both_graphs_fit() {
    Rig r;
    const auto ordinary = r.window(1, kShort), split = r.window(1, kLong);
    check(split != ordinary, "a long context captures a second graph");
    const size_t made = fake.made.size();
    check(r.window(1, kShort) == ordinary && r.window(1, kLong) == split, "both graphs are launched again");
    check(r.window(1, kThreshold - 2) == ordinary && r.window(1, kThreshold - 1) == split, "the threshold is exact");
    check(fake.made.size() == made && fake.destroyed.empty(), "no recapture and nothing freed");
}

// A short request, a long one whose split graph finds no VRAM, then a short one again.
void ordinary_graph_survives() {
    Rig r;
    const auto ordinary = r.window(1, kShort);
    const size_t made = fake.made.size();
    fake.fail = 1;
    check(r.window(1, kLong) == ordinary, "the long window runs on the ordinary graph");
    check(fake.refused == 1 && fake.made.size() == made, "one attempt, and no recapture of the ordinary graph");
    check(fake.destroyed.empty(), "the ordinary graph was not evicted for the optional one");
    check(r.window(1, kShort) == ordinary, "the next short request launches the graph captured before the failure");
    check(r.window(1, kLong) == ordinary && fake.refused == 1 && fake.made.size() == made,
          "the split graph is not tried again");
}

// The failing window has a width the ordinary bank has not captured yet: it is captured in the same call.
void ordinary_graph_captured_on_fallback() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1;
    const auto two = r.window(2, kLong);
    check(two != one && alive(one) && fake.destroyed.empty(), "only the missing width is captured");
    check(r.window(1, kShort) == one && r.window(2, kShort) == two, "both widths serve the next short request");
}

// A split graph of another width already works: it is dropped with the option, the ordinary ones stay.
void only_split_graphs_dropped() {
    Rig r;
    const auto one = r.window(1, kShort), two = r.window(2, kShort), split = r.window(1, kLong);
    fake.fail = 1;
    check(r.window(2, kLong) == two, "the ordinary graph of that width runs");
    check(fake.destroyed == std::vector<cudaGraphExec_t>{split}, "only the split graph is freed");
    check(r.window(1, kLong) == one && r.window(1, kShort) == one && r.window(2, kShort) == two, "the ordinary graphs stay");
}

// --lookup-max-t captures through prepare(): the same fallback, and the size is not reported as without VRAM.
void prepare_falls_back() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1;
    bool no_vram = true;
    check(r.ver.prepare(2, no_vram, r.err, kLong) && !no_vram, "the lookup window's size stays usable");
    check(fake.refused == 1, "prepare() tried the graph that run() would launch at this position");
    check(fake.last == cudaSuccess && fake.misuse.empty(), "no error is left pending");
    const auto two = fake.made.back();
    check(r.window(2, kLong) == two && r.window(1, kShort) == one && fake.destroyed.empty(), "the prepared graph runs");
}

// No VRAM for the ordinary graph either: the window fails as it does without the option, once, and the engine goes on.
void ordinary_graph_out_of_vram_too() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1000;
    check(!r.run(2, kLong) && !r.err.empty(), "the window reports the failure");
    check(fake.refused < 10, "the retry is bounded");
    fake.fail = 0;
    const auto next = r.window(1, kShort);
    check(alive(next) && (next == one || !alive(one)), "the next short request runs");
}

// The other way round: an ordinary graph needs the VRAM a split graph holds, with and without ordinary ones to spare.
void split_graphs_give_way() {
    for (const bool warm : {false, true}) {
        Rig r;
        const auto one = warm ? r.window(1, kShort) : nullptr;
        const auto split = r.window(1, kLong);
        fake.fail = 1;
        const auto two = r.window(2, kShort);
        check(two != split && alive(two), "the short request runs");
        check(fake.destroyed == std::vector<cudaGraphExec_t>{split}, "the split graph is freed for it, no ordinary one");
        check(!warm || r.window(1, kShort) == one, "the other ordinary graph stays");
        check(r.window(1, kLong) != split && r.window(2, kShort) == two, "both sides of the threshold go on");
    }
}

// An error that is not about memory ends the window, as for any graph: no silent fallback, no graph freed.
void other_errors_are_reported() {
    Rig r;
    const auto one = r.window(1, kShort);
    fake.fail = 1;
    fake.fail_with = cudaErrorInvalidValue;
    check(!r.run(1, kLong) && !r.err.empty() && fake.refused == 1, "the window reports the failure after one attempt");
    check(alive(one) && fake.destroyed.empty(), "the ordinary graph is untouched");
}

// Without the option there is one graph per width and the usual eviction, whatever the context.
void off_by_default() {
    unsetenv("STRATA_TOPK_SPLIT_AT");
    Rig r;
    const auto one = r.window(1, kShort);
    check(r.window(1, kLong) == one, "one graph for every context");
    fake.fail = 1;
    const auto two = r.window(2, kLong);
    check(alive(two) && fake.destroyed == std::vector<cudaGraphExec_t>{one}, "a new width evicts another as before");
}

}  // namespace

int main() {
    for (const char* name : {"STRATA_TOPK_SPLIT", "STRATA_TOPK_OLD", "STRATA_SELECT_LONG", "STRATA_Q4_OPT",
                             "STRATA_GRAPH_PRIO", "STRATA_TAP_FILE", "STRATA_EXP_MODE", "STRATA_EMULATE_CC"})
        unsetenv(name);
    // the decode path generate sets up for a GGUF model
    k::gr_set_fp32_activations(true);
    k::gr_set_native_mmvf(true);
    c::layer_set_fused_gr(true);
    c::layer_set_native_bf16(true);
    k::shared_expert_set_native_bf16(true);
    k::native_moe_combine_set_enabled(true);
    k::native_gdn_set_enabled(true);
    k::native_router_set_enabled(true);
    k::native_qsa_set_enabled(true);
    k::native_qsa_indexer_set_enabled(true);
    k::native_rope_set_enabled(true);
    setenv("STRATA_TOPK_SPLIT_AT", std::to_string(kThreshold).c_str(), 1);
    both_graphs_fit();
    ordinary_graph_survives();
    ordinary_graph_captured_on_fallback();
    only_split_graphs_dropped();
    prepare_falls_back();
    ordinary_graph_out_of_vram_too();
    split_graphs_give_way();
    other_errors_are_reported();
    off_by_default();
    std::puts("qsa_topk_fallback_test: PASS");
    return 0;
}
