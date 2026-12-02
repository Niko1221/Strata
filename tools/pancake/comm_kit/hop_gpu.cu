// hop_gpu.cu - what each CPU<->GPU hop of a decode window costs on THIS card, one TSV row per number (LEADS.md Part Z, MOD_PLAN.md
// "Product health 2026-12-01", spec 801).  Stand-alone (no engine, no model, no cmake): one file, CUDA or HIP.
//
//   CUDA (PC):   nvcc -O2 -arch=sm_75 -o hop_gpu hop_gpu.cu
//   HIP (box):   hipcc -O2 --offload-arch=gfx1100 -o hop_gpu hop_gpu.cu
//   run (idle box, nothing else on the GPU, ~1 min):   ./hop_gpu mode=all n=20000 nodes=1360 > hop_gpu.tsv
//
// Parameters (key=value, any order): mode=all|flag|sync|event|hostfn|graph|copy   n=<repeats, default 20000>   nodes=<kernels in the graph, 1360>
//   pauses=<ns list for the spin kernel, default 0,100,1000>   (the engine's wait_flag_ge uses __nanosleep(100) between two reads of the flag)
//
// Rows: hop <TAB> metric <TAB> value <TAB> unit <TAB> n <TAB> note.   A "wall" row is host time, a "gpu" row is event time.
//   flag     host-mapped flag round trip host -> GPU kernel -> host (one-way = half): what a per-layer ready flag costs when nothing else waits
//   sync     stream synchronize after an empty kernel (default schedule, then blocking-sync schedule)
//   event    event record + event synchronize / event query poll after an empty kernel
//   hostfn   launch-host-function callback latency (a host callback inside a stream)
//   graph    per-node cost of a captured graph of dependent kernels, 1 block (the 1,360-kernel window of LEADS.md), next to plain stream launches,
//            and the cost of a wait kernel whose flag is already set (a spin kernel that does not spin)
//   copy     small device->host and host->device copies (cudaMemcpy and Async + synchronize)
// Every kernel that spins is bounded (2 s of GPU clock) so a missed flag ends the run instead of hanging it.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuGetErrorString hipGetErrorString
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemset hipMemset
#define gpuMemcpy hipMemcpy
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuStream_t hipStream_t
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuEvent_t hipEvent_t
#define gpuEventCreate hipEventCreate
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventQuery hipEventQuery
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuHostAlloc(p, n) hipHostMalloc(p, n, hipHostMallocMapped | hipHostMallocCoherent)
#define gpuHostGetDevicePointer(d, h) hipHostGetDevicePointer(d, h, 0)
#define gpuHostFree hipHostFree
#define gpuGraph_t hipGraph_t
#define gpuGraphExec_t hipGraphExec_t
#define gpuStreamBeginCapture(s) hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal)
#define gpuStreamEndCapture hipStreamEndCapture
#define gpuGraphInstantiate(e, g) hipGraphInstantiate(e, g, nullptr, nullptr, 0)
#define gpuGraphLaunch hipGraphLaunch
#define gpuLaunchHostFunc hipLaunchHostFunc
#define gpuSetDeviceFlags hipSetDeviceFlags
#define gpuDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define gpuDeviceReset hipDeviceReset
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceProp hipDeviceProp_t
#else
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuGetErrorString cudaGetErrorString
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemset cudaMemset
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuStream_t cudaStream_t
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuEvent_t cudaEvent_t
#define gpuEventCreate cudaEventCreate
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventQuery cudaEventQuery
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuHostAlloc(p, n) cudaHostAlloc(p, n, cudaHostAllocMapped | cudaHostAllocPortable)
#define gpuHostGetDevicePointer(d, h) cudaHostGetDevicePointer(d, h, 0)
#define gpuHostFree cudaFreeHost
#define gpuGraph_t cudaGraph_t
#define gpuGraphExec_t cudaGraphExec_t
#define gpuStreamBeginCapture(s) cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)
#define gpuStreamEndCapture cudaStreamEndCapture
#define gpuGraphInstantiate(e, g) cudaGraphInstantiate(e, g, 0)
#define gpuGraphLaunch cudaGraphLaunch
#define gpuLaunchHostFunc cudaLaunchHostFunc
#define gpuSetDeviceFlags cudaSetDeviceFlags
#define gpuDeviceScheduleBlockingSync cudaDeviceScheduleBlockingSync
#define gpuDeviceReset cudaDeviceReset
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceProp cudaDeviceProp
#endif

#define CK(x) do { gpuError_t e_ = (x); if (e_ != gpuSuccess) { std::fprintf(stderr, "ERROR %s:%d %s: %s\n", __FILE__, __LINE__, #x, gpuGetErrorString(e_)); std::exit(2); } } while (0)

using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

static FILE* g_out = stdout;
static void row(const char* hop, const char* metric, double v, const char* unit, long n, const char* note = "") {
    std::fprintf(g_out, "%s\t%s\t%.3f\t%s\t%ld\t%s\n", hop, metric, v, unit, n, note);
    std::fflush(g_out);
}

__device__ __forceinline__ unsigned long long now_ns() {
#if defined(__HIPCC__)
    return wall_clock64() * 10ull;
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
__device__ __forceinline__ void pause_ns(unsigned ns) {
    if (ns == 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#else
    __nanosleep(ns);
#endif
}

// the engine's wait_flag_ge: spin on a host-mapped word, sleep between reads (ns = 0: no sleep)
__global__ void wait_flag(const volatile uint32_t* flag, uint32_t value, unsigned ns) {
    const unsigned long long t0 = now_ns();
    uint32_t it = 0;
    while (*flag < value) {
        pause_ns(ns);
        if ((++it & 255u) == 0u && now_ns() - t0 > 2000000000ull) break;
    }
    __threadfence_system();
}
// persistent ping-pong: wait for to_gpu >= i, answer by to_host = i
__global__ void pingpong(const volatile uint32_t* to_gpu, volatile uint32_t* to_host, int n, unsigned ns) {
    const unsigned long long t0 = now_ns();
    for (int i = 1; i <= n; ++i) {
        uint32_t it = 0;
        while (*to_gpu < (uint32_t) i) {
            pause_ns(ns);
            if ((++it & 255u) == 0u && now_ns() - t0 > 4000000000ull) return;
        }
        *to_host = (uint32_t) i;
        __threadfence_system();
    }
}
__global__ void empty_kernel() {}
__global__ void tiny(float* x) { x[threadIdx.x] = x[threadIdx.x] * 1.0001f + 1.0f; }

static std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        v.push_back(std::atof(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}

static void mode_flag(int n, const std::vector<double>& pauses) {
    uint32_t *hf_to_gpu, *hf_to_host, *df_to_gpu, *df_to_host;
    CK(gpuHostAlloc((void**) &hf_to_gpu, 64));
    CK(gpuHostAlloc((void**) &hf_to_host, 64));
    CK(gpuHostGetDevicePointer((void**) &df_to_gpu, hf_to_gpu));
    CK(gpuHostGetDevicePointer((void**) &df_to_host, hf_to_host));
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    for (double pn : pauses) {
        *(volatile uint32_t*) hf_to_gpu = 0;
        *(volatile uint32_t*) hf_to_host = 0;
        pingpong<<<1, 1, 0, s>>>(df_to_gpu, df_to_host, n, (unsigned) pn);
        auto t0 = clk::now();
        for (int i = 1; i <= n; ++i) {
            *(volatile uint32_t*) hf_to_gpu = (uint32_t) i;
            long spin = 0;
            while (*(volatile uint32_t*) hf_to_host < (uint32_t) i) {
                if ((++spin & 0xfffff) == 0 && us_since(t0) > 5e6) { std::fprintf(stderr, "flag: timeout at i=%d\n", i); break; }
            }
        }
        const double us = us_since(t0);
        CK(gpuStreamSynchronize(s));
        char note[96];
        std::snprintf(note, sizeof note, "spin pause %g ns; persistent kernel, host spins; one-way = half", pn);
        row("flag", "round_trip_mean", us / n, "us", n, note);
        row("flag", "one_way_est", us / n / 2, "us", n, note);
    }
    // a wait kernel that starts AFTER the host raised the flag (the flag is already set: its cost is the launch + a read)
    {
        *(volatile uint32_t*) hf_to_gpu = 1;
        gpuEvent_t a, b;
        CK(gpuEventCreate(&a));
        CK(gpuEventCreate(&b));
        for (int i = 0; i < 20; ++i) wait_flag<<<1, 1, 0, s>>>(df_to_gpu, 1, 100);
        CK(gpuStreamSynchronize(s));
        CK(gpuEventRecord(a, s));
        for (int i = 0; i < n; ++i) wait_flag<<<1, 1, 0, s>>>(df_to_gpu, 1, 100);
        CK(gpuEventRecord(b, s));
        CK(gpuEventSynchronize(b));
        float ms;
        CK(gpuEventElapsedTime(&ms, a, b));
        row("flag", "satisfied_wait_kernel", 1000.0 * ms / n, "us", n, "stream launches back to back, flag already set (gpu events)");
    }
    CK(gpuHostFree(hf_to_gpu));
    CK(gpuHostFree(hf_to_host));
}

static void mode_sync(int n) {
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    empty_kernel<<<1, 1, 0, s>>>();
    CK(gpuStreamSynchronize(s));
    auto t0 = clk::now();
    for (int i = 0; i < n; ++i) {
        empty_kernel<<<1, 1, 0, s>>>();
        CK(gpuStreamSynchronize(s));
    }
    row("sync", "launch_plus_stream_sync", us_since(t0) / n, "us", n, "empty kernel, then stream synchronize, idle stream each time");
    // sync on an idle stream (nothing queued)
    auto t1 = clk::now();
    for (int i = 0; i < n; ++i) CK(gpuStreamSynchronize(s));
    row("sync", "idle_stream_sync", us_since(t1) / n, "us", n, "stream synchronize with nothing queued");
    // launch alone (host side cost of one launch, queue not yet drained)
    auto t2 = clk::now();
    for (int i = 0; i < 2000; ++i) empty_kernel<<<1, 1, 0, s>>>();
    const double launch_us = us_since(t2) / 2000;
    CK(gpuStreamSynchronize(s));
    row("sync", "launch_host_cost", launch_us, "us", 2000, "host time of one empty-kernel launch into a busy queue");
}

static void mode_event(int n) {
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    gpuEvent_t e;
    CK(gpuEventCreate(&e));
    empty_kernel<<<1, 1, 0, s>>>();
    CK(gpuStreamSynchronize(s));
    auto t0 = clk::now();
    for (int i = 0; i < n; ++i) {
        empty_kernel<<<1, 1, 0, s>>>();
        CK(gpuEventRecord(e, s));
        CK(gpuEventSynchronize(e));
    }
    row("event", "record_plus_event_sync", us_since(t0) / n, "us", n, "empty kernel, event record, event synchronize");
    auto t1 = clk::now();
    long polls = 0;
    for (int i = 0; i < n; ++i) {
        empty_kernel<<<1, 1, 0, s>>>();
        CK(gpuEventRecord(e, s));
        while (gpuEventQuery(e) != gpuSuccess) ++polls;
    }
    row("event", "record_plus_event_query_poll", us_since(t1) / n, "us", n, "same, host polls gpuEventQuery in a tight loop");
    row("event", "query_polls_per_event", (double) polls / n, "calls", n, "");
}

struct CbState { clk::time_point t_launch; double us = 0; bool done = false; };
static void
#if !defined(__HIPCC__) && defined(_WIN32)
CUDART_CB
#endif
host_cb(void* p) {
    CbState* st = (CbState*) p;
    st->us = us_since(st->t_launch);
    st->done = true;
}
static void mode_hostfn(int n) {
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    CbState st;
    double sum = 0, mx = 0;
    int m = n < 2000 ? n : 2000;
    for (int i = 0; i < m; ++i) {
        st.done = false;
        st.t_launch = clk::now();
        empty_kernel<<<1, 1, 0, s>>>();
        CK(gpuLaunchHostFunc(s, host_cb, &st));
        while (!*(volatile bool*) &st.done) {}
        sum += st.us;
        if (st.us > mx) mx = st.us;
        CK(gpuStreamSynchronize(s));
    }
    row("hostfn", "kernel_to_callback_mean", sum / m, "us", m, "launch time to the callback running on the driver thread (host spins on a flag)");
    row("hostfn", "kernel_to_callback_max", mx, "us", m, "");
}

static void mode_graph(int n, int nodes) {
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    float* x;
    CK(gpuMalloc((void**) &x, 1 << 20));
    CK(gpuMemset(x, 0, 1 << 20));
    uint32_t *hf, *df;
    CK(gpuHostAlloc((void**) &hf, 64));
    CK(gpuHostGetDevicePointer((void**) &df, hf));
    *(volatile uint32_t*) hf = 1;
    gpuEvent_t a, b;
    CK(gpuEventCreate(&a));
    CK(gpuEventCreate(&b));
    for (int kind = 0; kind < 2; ++kind) {   // 0: dependent tiny kernels, 1: dependent wait kernels with the flag already set
        gpuGraph_t g;
        gpuGraphExec_t ge;
        CK(gpuStreamBeginCapture(s));
        for (int i = 0; i < nodes; ++i) {
            if (kind == 0) tiny<<<1, 64, 0, s>>>(x);
            else wait_flag<<<1, 1, 0, s>>>(df, 1, 100);
        }
        CK(gpuStreamEndCapture(s, &g));
        CK(gpuGraphInstantiate(&ge, g));
        CK(gpuGraphLaunch(ge, s));
        CK(gpuStreamSynchronize(s));
        const int reps = n / nodes < 5 ? 5 : n / nodes;
        auto h0 = clk::now();
        CK(gpuEventRecord(a, s));
        for (int it = 0; it < reps; ++it) CK(gpuGraphLaunch(ge, s));
        const double launch_us = us_since(h0);
        CK(gpuEventRecord(b, s));
        CK(gpuEventSynchronize(b));
        float ms;
        CK(gpuEventElapsedTime(&ms, a, b));
        const char* what = kind == 0 ? "tiny" : "wait_set";
        char met[64], note[128];
        std::snprintf(met, sizeof met, "graph_%s_per_node", what);
        std::snprintf(note, sizeof note, "%d dependent 1-block kernels per graph, %d launches, gpu events (LEADS.md note: about 2.8 us on gfx1100)", nodes, reps);
        row("graph", met, 1000.0 * ms / reps / nodes, "us", (long) reps * nodes, note);
        std::snprintf(met, sizeof met, "graph_%s_launch_call", what);
        row("graph", met, launch_us / reps, "us", reps, "host time of one graph launch call (queue not drained)");
        // one launch from idle, to the end: the per-window cost of the graph as the engine pays it
        double tot = 0;
        for (int it = 0; it < 20; ++it) {
            CK(gpuStreamSynchronize(s));
            auto t0 = clk::now();
            CK(gpuGraphLaunch(ge, s));
            CK(gpuStreamSynchronize(s));
            tot += us_since(t0);
        }
        std::snprintf(met, sizeof met, "graph_%s_one_launch_wall", what);
        row("graph", met, tot / 20, "us", 20, "launch from idle + stream synchronize, whole graph");
        // plain stream launches of the same chain (what the engine pays without graphs)
        CK(gpuStreamSynchronize(s));
        auto t1 = clk::now();
        CK(gpuEventRecord(a, s));
        for (int i = 0; i < nodes; ++i) {
            if (kind == 0) tiny<<<1, 64, 0, s>>>(x);
            else wait_flag<<<1, 1, 0, s>>>(df, 1, 100);
        }
        CK(gpuEventRecord(b, s));
        const double enq_us = us_since(t1);
        CK(gpuEventSynchronize(b));
        CK(gpuEventElapsedTime(&ms, a, b));
        std::snprintf(met, sizeof met, "stream_%s_per_node", what);
        row("graph", met, 1000.0 * ms / nodes, "us", nodes, "same chain by plain launches, gpu events");
        std::snprintf(met, sizeof met, "stream_%s_enqueue_per_node", what);
        row("graph", met, enq_us / nodes, "us", nodes, "host time to enqueue one launch");
    }
    CK(gpuHostFree(hf));
}

static void mode_copy(int n) {
    gpuStream_t s;
    CK(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
    char* d;
    CK(gpuMalloc((void**) &d, 1 << 20));
    std::vector<char> h(1 << 20);
    for (int bytes : {4, 4096, 65536}) {
        auto t0 = clk::now();
        for (int i = 0; i < n; ++i) CK(gpuMemcpy(h.data(), d, bytes, gpuMemcpyDeviceToHost));
        char note[64];
        std::snprintf(note, sizeof note, "%d bytes, synchronous copy", bytes);
        row("copy", "d2h_sync_memcpy", us_since(t0) / n, "us", n, note);
        auto t1 = clk::now();
        for (int i = 0; i < n; ++i) CK(gpuMemcpy(d, h.data(), bytes, gpuMemcpyHostToDevice));
        row("copy", "h2d_sync_memcpy", us_since(t1) / n, "us", n, note);
    }
    CK(gpuFree(d));
}

int main(int argc, char** argv) {
    std::string mode = "all", pauses = "0,100,1000", out;
    int n = 20000, nodes = 1360;
    bool blocking = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        size_t e = a.find('=');
        if (e == std::string::npos) continue;
        std::string k = a.substr(0, e), v = a.substr(e + 1);
        if (k == "mode") mode = v;
        else if (k == "n") n = std::atoi(v.c_str());
        else if (k == "nodes") nodes = std::atoi(v.c_str());
        else if (k == "pauses") pauses = v;
        else if (k == "out") out = v;
        else if (k == "blocking") blocking = v == "1";
    }
    if (!out.empty()) {
        g_out = std::fopen(out.c_str(), "w");
        if (!g_out) { std::fprintf(stderr, "cannot open %s\n", out.c_str()); return 2; }
    }
    if (blocking) CK(gpuSetDeviceFlags(gpuDeviceScheduleBlockingSync));
    gpuDeviceProp prop;
    CK(gpuGetDeviceProperties(&prop, 0));
    std::fprintf(g_out, "hop\tmetric\tvalue\tunit\tn\tnote\n");
    row("device", prop.name, 0, "name", 0, blocking ? "blocking-sync schedule" : "default schedule");
    const bool all = mode == "all";
    if (all || mode == "flag") mode_flag(n, parse_list(pauses));
    if (all || mode == "sync") mode_sync(n);
    if (all || mode == "event") mode_event(n);
    if (all || mode == "hostfn") mode_hostfn(n);
    if (all || mode == "graph") mode_graph(n, nodes);
    if (all || mode == "copy") mode_copy(n < 5000 ? n : 5000);
    CK(gpuDeviceSynchronize());
    if (g_out != stdout) std::fclose(g_out);
    return 0;
}
