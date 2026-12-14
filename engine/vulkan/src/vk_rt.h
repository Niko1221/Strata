// engine/vulkan/src/vk_rt.h - Vulkan runtime face for the strata engine.
//
// Mirrors engine/metal/src/mtl_rt.h's mtl::Context API 1:1 so model runners
// (src/<model>/metal/*.h) port mechanically: s/mtl::/vk::/. Semantics that
// differ from Metal are documented per method; anything the device cannot
// do returns the same "could not" values the Metal side uses.
//
// Phase 1 scope (see docs/PORT_PLAN.md): instance/device/queue, host-visible
// alloc + zero-copy wrap, runtime GLSL->SPIR-V compile via shaderc (or
// glslang), pipeline with VkSpecializationInfo constants, run/run_graph tape
// executor, run_graph_flat, now_s/read_file. run_icb and set_seg_fill are
// stubs that report "not available" until proven needed.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vk {

struct Buffer {
    void* handle = nullptr;  // opaque: VkBuffer (+ VkDeviceMemory owned by the runtime)
    void* ptr = nullptr;     // CPU address (host-visible storage, the shared-storage equivalent)
    size_t bytes = 0;
    // A buffer longer than maxStorageBufferRange: overlapping chunks every
    // `stride` bytes (mirrors the Metal chunked-wrap scheme).
    std::shared_ptr<std::vector<void*>> chunks;
    size_t stride = 0;
    size_t bias = 0;
    std::shared_ptr<std::vector<size_t>> starts;  // wrap_ranges region starts
    template <class T> T* as() const { return static_cast<T*>(ptr); }
    // Bytes a binding at byte offset `off` reaches: the tail of the chunk that
    // run_graph binds for that offset. Reads past it return zeros.
    size_t span_at(size_t off) const;
};

// Shared drain-wait budget for alloc retries. One instance is threaded
// through alloc()'s internal recursion so a big refusal cannot stack a fresh
// 120 s window per retry level (wB4 review): a successful alloc clears it
// (progress resets the clock); a refusal under an expired window fails fast
// instead of waiting. `now` is the fake-clock seam for tests.
struct DrainBudget {
    std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::time_point::max();
    std::chrono::seconds window{120};
    std::function<std::chrono::steady_clock::time_point()> now =
        [] { return std::chrono::steady_clock::now(); };
    bool waiting() const {
        return deadline != std::chrono::steady_clock::time_point::max();
    }
    void refuse() { if (!waiting()) deadline = now() + window; }
    void progress() { deadline = std::chrono::steady_clock::time_point::max(); }
    bool expired() { return waiting() && now() >= deadline; }
};

struct Pipeline {
    void* handle = nullptr;  // opaque: VkPipeline (+ VkPipelineLayout)
    uint32_t max_threads = 0;  // maxComputeWorkGroupInvocations
    uint32_t simd_width = 0;   // subgroupSize
    int static_tg_mem = 0;     // declared shared-memory bytes
    std::string name;
};

// Specialization constants, same role as Metal's function constants:
// constant_id -> int/bool/uint value, applied via VkSpecializationInfo.
struct Constants {
    struct V { int index; int type; uint32_t v; };  // type 0 int, 1 bool, 2 uint
    std::vector<V> vals;
    Constants& i(int idx, int v) { vals.push_back({idx, 0, (uint32_t)v}); return *this; }
    Constants& b(int idx, bool v) { vals.push_back({idx, 1, (uint32_t)v}); return *this; }
    Constants& u(int idx, uint32_t v) { vals.push_back({idx, 2, v}); return *this; }
};

struct Arg {
    const Buffer* buf = nullptr;
    size_t off = 0;
    // bind -1: next declared descriptor binding in ascending order (args are
    // listed in Metal [[buffer(n)]] order, skipping unused indices).
    // bind >=0: pin this arg to that descriptor binding.
    int bind = -1;
    // Arrayed bindings (e.g. sec4[4] chunk select): extra elements.
    const Buffer* extra[3] = {};
    int n_bufs = 1;
    std::vector<uint8_t> bytes;
    static Arg B(const Buffer& b, size_t off = 0) { Arg a; a.buf = &b; a.off = off; return a; }
    static Arg BAt(const Buffer& b, int binding, size_t off = 0) {
        Arg a = B(b, off); a.bind = binding; return a;
    }
    // n<=4 buffers bound to one arrayed binding (e.g. sec4[4]).
    static Arg BArr(const Buffer* bs, int n, int binding, size_t off = 0) {
        Arg a; a.buf = &bs[0]; a.off = off; a.bind = binding; a.n_bufs = n;
        for (int i = 1; i < n && i < 4; ++i) a.extra[i - 1] = &bs[i];
        return a;
    }
    template <class T> static Arg V(const T& v) {
        Arg a; a.bytes.resize(sizeof(T)); std::memcpy(a.bytes.data(), &v, sizeof(T)); return a;
    }
};

struct Dispatch {
    const Pipeline* p = nullptr;
    std::vector<Arg> args;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t tg[3] = {32, 1, 1};
    uint32_t tg_mem = 0;              // shared (workgroup) memory bytes
    const Buffer* indirect = nullptr; // grid read from a GPU buffer (vkCmdDispatchIndirect)
    size_t ind_off = 0;
    bool barrier = true;              // vkCmdPipelineBarrier before this dispatch
    bool host_sync = false;           // COMPUTE->HOST barrier after, exposing writes to host reads
};

struct FlatArg {
    const Buffer* buf = nullptr;
    size_t off = 0;
    int8_t bind = -1;
    const Buffer* extra[3] = {};
    uint8_t n_bufs = 1;
    uint8_t val_len = 0;
    uint8_t val[64]{};
    static FlatArg B(const Buffer& b, size_t off = 0) noexcept {
        FlatArg a; a.buf = &b; a.off = off; return a;
    }
    template <class T> static FlatArg V(const T& v) noexcept {
        static_assert(sizeof(T) <= 64);
        FlatArg a; a.val_len = sizeof(T);
        std::memcpy(a.val, &v, sizeof(T)); return a;
    }
    static FlatArg from_arg(const Arg& a) noexcept {
        FlatArg f;
        f.buf = a.buf; f.off = a.off; f.bind = (int8_t)a.bind;
        f.n_bufs = (uint8_t)a.n_bufs;
        for (int i = 0; i < 3; ++i) f.extra[i] = a.extra[i];
        f.val_len = (uint8_t)std::min<size_t>(a.bytes.size(), 64);
        std::memcpy(f.val, a.bytes.data(), f.val_len);
        return f;
    }
};

struct FlatDispatch {
    const Pipeline* p = nullptr;
    FlatArg args[16]{};
    uint8_t n_args = 0;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t tg[3] = {32, 1, 1};
    uint32_t tg_mem = 0;
    const Buffer* indirect = nullptr;
    size_t ind_off = 0;
    bool barrier = true;
    void push_arg(const FlatArg& a) noexcept {
        if (n_args < 16) args[n_args++] = a;
    }
};

void require_fit(const Pipeline& p, uint32_t threads, const char* where);
inline void require_fit(const Dispatch& d, const char* where = "dispatch") {
    require_fit(*d.p, d.tg[0] * d.tg[1] * d.tg[2], where);
}

class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    std::string device_name() const;
    // VK_KHR_cooperative_matrix + supported types, queried at Context() time.
    // Phase 3's prefill GEMM (the mpp_mm equivalent) keys off this.
    bool has_cooperative_matrix() const;
    int gpu_core_count() const;                  // shading units where reported (0 if unknown)
    uint64_t physical_memory_bytes() const;      // host RAM (sysconf), the UMA pool on Apple Silicon
    uint64_t recommended_working_set() const;    // device memory heap size
    uint64_t vram_free() const;                  // free bytes in the VRAM-only heap; 0 on UMA (no such heap)
    uint64_t max_buffer_length() const;          // maxStorageBufferRange

    // Runtime compile: .comp GLSL files (+ prelude defines) -> SPIR-V module
    // set ("library" id). Uses shaderc when available; fatal-log on failure
    // like the Metal side. compile_try returns -1 with *why set.
    int compile(const std::vector<std::string>& files, const std::string& prelude = "", bool fast_math = false);
    // Concatenate files into ONE translation unit (prelude-file convention:
    // compile_cat({common.glsl, moe_common.glsl, kernel.comp})). Module is
    // keyed by the last file's stem. Returns library id or -1.
    int compile_cat(const std::vector<std::string>& files, const std::string& prelude = "",
                    bool fast_math = false);
    int compile_try(const std::vector<std::string>& files, const std::string& prelude, bool fast_math,
                    std::string* why);
    Pipeline pipeline(int lib, const std::string& fn, const Constants& c = {});
    Pipeline pipeline_uncached(int lib, const std::string& fn, const Constants& c);

    Buffer alloc(size_t bytes);                      // host-visible+coherent, zeroed
    Buffer alloc_device(size_t bytes, bool vram_only = false);  // DEVICE_LOCAL, GPU-fill zeroed; .ptr=null
    // Zero-copy wrap of page-aligned host memory (VK_EXT_external_memory_host
    // or host-visible imported pointer). On asahi the UMA heap makes this the
    // Metal shared-storage equivalent. Falls back to alloc+copy when the
    // driver refuses the import, keeping callers' semantics intact.
    Buffer wrap(void* page_aligned, size_t bytes);
    Buffer wrap(void* page_aligned, size_t bytes, size_t max_span);
    Buffer wrap_ranges(void* page_aligned, const std::vector<std::pair<size_t, size_t>>& ranges);
    void free(Buffer& b);
    // Byte transfers that also reach unmapped alloc_device buffers. An op whose
    // buffers are all mapped runs on the host (memset/memcpy, the UMA path); the
    // rest run in one transfer submit. Ops in one call must not overlap. Reads and
    // writes stage through a host buffer: reserve_transfer() makes it at init,
    // since some drivers refuse fresh host allocations in a loaded process.
    struct Transfer {
        enum Kind { Zero, Copy, Read, Write } kind;
        const Buffer* dst = nullptr; size_t dst_off = 0;
        const Buffer* src = nullptr; size_t src_off = 0;
        size_t n = 0;
        void* host_dst = nullptr;        // Read
        const void* host_src = nullptr;  // Write
    };
    static Transfer zero(const Buffer& b, size_t off, size_t n) { return {Transfer::Zero, &b, off, nullptr, 0, n}; }
    static Transfer copy(const Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t n) {
        return {Transfer::Copy, &dst, doff, &src, soff, n};
    }
    static Transfer read(const Buffer& src, size_t off, void* dst, size_t n) {
        return {Transfer::Read, nullptr, 0, &src, off, n, dst};
    }
    static Transfer write(const Buffer& dst, size_t off, const void* src, size_t n) {
        return {Transfer::Write, &dst, off, nullptr, 0, n, nullptr, src};
    }
    void transfer(const std::vector<Transfer>& ops);
    void reserve_transfer(size_t bytes);
    uint64_t allocated() const { return allocated_; }
    // Metal-parity shims (Vulkan has no residency/family distinctions):
    Buffer alloc_untracked(size_t bytes) { return alloc(bytes); }
    void enable_residency_set() {}
    bool has_family_apple(int /*n*/) const;   // device name contains "Apple"
    bool supports_vulkan4() const;            // cooperative-matrix present

    // Dispatch tapes: one VkCommandBuffer; vkCmdPipelineBarrier only before
    // Dispatches with `barrier` set (Metal concurrent-encoder equivalent).
    double run(const std::vector<Dispatch>& ds, int reps = 1, bool concurrent = false,
               bool barrier_between = false);
    double run_graph(const std::vector<Dispatch>& ds, size_t count = (size_t)-1);
    // run_graph in three steps, so a tape can be recorded while an earlier one runs:
    // record_graph builds the command buffer; submit starts it; wait blocks until it is done and frees it
    // (returns submit-to-done wall seconds). discard frees a recorded tape that will not run.
    // free() (or any descriptor-cache drop) makes recorded tapes stale: check fresh() before submit.
    // free() fails while a submitted tape has not been waited.
    struct Recorded {
        void* cb = nullptr;
        void* fence = nullptr;
        void* qpool = nullptr;
        std::vector<std::string> names;   // pipeline per dispatch, for STRATA_VK_TIME_GRAPH
        double t_submit = 0;
        uint64_t epoch = 0;
    };
    bool fresh(const Recorded& r) const;
    Recorded record_graph(const std::vector<Dispatch>& ds, size_t count = (size_t)-1);
    void submit(Recorded& r);
    double wait(Recorded& r);
    void discard(Recorded& r);
    double run_graph_flat(const FlatDispatch* ds, size_t count);
    // Second-queue async graph: same guarantee as run_graph_async.
    void* run_graph_async(const std::vector<Dispatch>& ds);
    double wait_async(void* token);
    // Host-cut segmented graph (SSD expert streaming handshake).
    double run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts,
                         void (*at_cut)(void*, int), void* user);
    double run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts,
                         const std::vector<int>& waits, void (*at_cut)(void*, int), void* user);

    void* mark();
    void wait_mark(void* token);
    void drop_mark(void* token);
    void split_runs();
    void flush_runs();
    double run_wall(const std::vector<Dispatch>& ds, int reps, double* gpu_seconds = nullptr);
    double run_icb(const std::vector<Dispatch>& ds, int reps, bool barrier_between);
    void warm(const std::vector<Dispatch>& ds, double seconds = 0.3);

    // Determinism pin, same contract as Metal's.
    void lock_safe_math();
    bool safe_math_locked() const { return safe_math_locked_; }

    // GPU-clock filler; Phase 1 stub ("not available") until asahi governor
    // behavior is measured.
    std::string set_seg_fill(int mode);
    int seg_fill_mode() const;

    // Segment timing, same layout as Metal's SegTiming.
    static constexpr int kMaxCuts = 64;
    struct SegTiming {
        double encode_ms = 0, spin_ms = 0, cut_ms = 0, commit_ms = 0, wait_ms = 0, gpu_ms = 0;
        uint64_t n_cb = 0, n_enc = 0, n_cut = 0, n_dis = 0, n_dis_plain = 0;
        double spin_at[kMaxCuts] = {};
        double cut_at[kMaxCuts] = {};
        uint64_t n_at[kMaxCuts] = {};
    };
    const SegTiming& seg_timing() const { return seg_tm_; }
    void reset_seg_timing() { seg_tm_ = SegTiming(); }
    void restore_seg_timing(const SegTiming& t) { seg_tm_ = t; }

    std::string ggml_common_path;
    std::string kernel_dir;

private:
    struct Impl;
    Buffer alloc(size_t bytes, DrainBudget& drain);
    Impl* impl_ = nullptr;
    uint64_t allocated_ = 0;
    SegTiming seg_tm_;
    Buffer xfer_stage_;
    bool safe_math_locked_ = false;
};

double now_s();
std::string read_file(const std::string& path);
const char* deterministic_env_violation();

}  // namespace vk
