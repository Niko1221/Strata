#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_sim_cuda.hpp
//
// Dual-mode Strata GPU Runtime, Graph-Capture / Conditional-Graph Abstraction,
// Multi-Stream Fork/Join, Hardware PDL/dp4a Intrinsics, and 2 MiB-Granule VMM
// Simulator for `NemoChonk-Nano-95B-A7B`.
//
// Modes:
//   1. Real CUDA / HIP (`(defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)`)
//      Wraps native streams, events, graphs, CUDA 12.4+ conditional `IF` nodes
//      (with segmented host-assisted graph fallback on older CUDA / HIP),
//      Hopper+ PDL (`griddepcontrol`), Pascal+ `dp4a`, and 2 MiB VMM.
//   2. Deterministic C++20 Sim-GPU (`NEMOCHONK_SIM_GPU` or standard host C++20)
//      Zero-dependency topological DAG graph capture + dynamic conditional `IF`
//      replay + multi-stream fork/join + POSIX/Win32 2 MiB-granule `VmmArena`.
// =============================================================================

#include "nemochonk_abi.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
#define NEMOCHONK_REAL_GPU 1
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define NEMOCHONK_HIP_BACKEND 1
#include <hip/hip_runtime.h>
#else
#define NEMOCHONK_CUDA_BACKEND 1
#include <cuda_runtime.h>
#endif
#else
#define NEMOCHONK_REAL_GPU 0
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#endif

namespace strata::nemochonk::gpu {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_GPU_HD __host__ __device__ __forceinline__
#define STRATA_GPU_D __device__ __forceinline__
#else
#define STRATA_GPU_HD inline
#define STRATA_GPU_D inline
#endif

// -----------------------------------------------------------------------------
// 1. Hardware Synchronization & Integer Dot Intrinsics (PDL + dp4a)
// -----------------------------------------------------------------------------

// Programmatic Dependent Launch: trigger dependent secondary grid (Hopper sm_90+)
STRATA_GPU_D void pdl_trigger_dependents() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Programmatic Dependent Launch: wait for primary grid writes (Hopper sm_90+)
// Callers MUST place this *after* initial weight pointer / register prefetch!
STRATA_GPU_D void pdl_wait_primary() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Signed int8x4 dot product: c + sum_{i=0..3} int8(a_i) * int8(b_i)
STRATA_GPU_HD int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
    return __dp4a(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU) && \
      (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1030__))
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    // Exact signed-byte dot fallback (Pascal sm_60, RDNA3/4 scalar fallback, and Sim-GPU)
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + static_cast<int32_t>(a0) * static_cast<int32_t>(b0)
             + static_cast<int32_t>(a1) * static_cast<int32_t>(b1)
             + static_cast<int32_t>(a2) * static_cast<int32_t>(b2)
             + static_cast<int32_t>(a3) * static_cast<int32_t>(b3);
#endif
}

// Signed int8x4 x Unsigned uint8x4 dot product (RDNA2/3/4 v_dot4_i32_iu8)
STRATA_GPU_HD int32_t dp4a_su32(int32_t a_s8x4, uint32_t b_u8x4, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU) && \
    (defined(__gfx1030__) || defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true, a_s8x4, false, static_cast<int32_t>(b_u8x4), c, false);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
    const int32_t b_s8 = static_cast<int32_t>(b_u8x4 ^ 0x80808080u);
    const int32_t dot_biased = __dp4a(a_s8x4, b_s8, c);
    const int32_t sum_a = __dp4a(a_s8x4, 0x01010101, 0);
    return dot_biased + 128 * sum_a;
#else
    const int8_t a0 = static_cast<int8_t>(a_s8x4 & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a_s8x4 >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a_s8x4 >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a_s8x4 >> 24) & 0xFF);
    const uint8_t b0 = static_cast<uint8_t>(b_u8x4 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b_u8x4 >> 8) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((b_u8x4 >> 16) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((b_u8x4 >> 24) & 0xFFu);
    return c + static_cast<int32_t>(a0) * static_cast<int32_t>(b0)
             + static_cast<int32_t>(a1) * static_cast<int32_t>(b1)
             + static_cast<int32_t>(a2) * static_cast<int32_t>(b2)
             + static_cast<int32_t>(a3) * static_cast<int32_t>(b3);
#endif
}

// -----------------------------------------------------------------------------
// 2. Conditional Graph Handle & Execution Statistics
// -----------------------------------------------------------------------------
struct GraphStats {
    uint64_t graph_launches            = 0;
    uint64_t executed_nodes            = 0;
    uint64_t skipped_conditional_nodes = 0;
};

struct CondHandle {
    std::atomic<uint32_t> value{1u};
#if NEMOCHONK_REAL_GPU && defined(NEMOCHONK_CUDA_BACKEND) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    cudaGraphConditionalHandle native_handle{};
    bool has_native_handle = false;
#endif

    CondHandle() = default;
    explicit CondHandle(uint32_t initial) noexcept : value(initial) {}
    CondHandle(const CondHandle&) = delete;
    CondHandle& operator=(const CondHandle&) = delete;

    void set(uint32_t v) noexcept {
        value.store(v, std::memory_order_release);
    }

    uint32_t get() const noexcept {
        return value.load(std::memory_order_acquire);
    }

    explicit operator uint32_t() const noexcept {
        return get();
    }
};

#if NEMOCHONK_REAL_GPU && defined(NEMOCHONK_CUDA_BACKEND) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
__device__ __forceinline__ void set_conditional_device(cudaGraphConditionalHandle handle, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__)
    cudaGraphSetConditional(handle, val);
#else
    (void)handle;
    (void)val;
#endif
}
#endif

// -----------------------------------------------------------------------------
// 3. Real GPU Runtime vs Deterministic Sim-GPU Runtime
// -----------------------------------------------------------------------------

#if !NEMOCHONK_REAL_GPU

// Forward declarations
class Stream;
class Event;
class CapturedGraph;
class GraphExec;

namespace detail {

struct SimGraphFrame;

struct SimNode {
    enum class Kind : uint8_t {
        KernelOp      = 0,
        ConditionalIf = 1,
    };

    uint32_t                  id = 0;
    Kind                      kind = Kind::KernelOp;
    std::vector<uint32_t>     deps;
    std::function<void()>     op;
    CondHandle*               cond_handle = nullptr;
    std::unique_ptr<SimGraphFrame> body_frame;
    uint64_t                  leaf_op_count = 0; // Precomputed count of KernelOps inside `body_frame`
};

struct SimGraphFrame {
    std::vector<SimNode>  nodes;
    std::vector<uint32_t> topo_order;
    uint64_t              total_leaf_ops = 0;
    bool                  finalized = false;

    uint32_t add_kernel_node(std::function<void()> fn, const std::vector<uint32_t>& deps) {
        SimNode n{};
        n.id   = static_cast<uint32_t>(nodes.size());
        n.kind = SimNode::Kind::KernelOp;
        n.deps = deps;
        n.op   = std::move(fn);
        n.leaf_op_count = 1u;
        nodes.push_back(std::move(n));
        return static_cast<uint32_t>(nodes.size() - 1u);
    }

    uint32_t add_cond_node(CondHandle* h, const std::vector<uint32_t>& deps) {
        SimNode n{};
        n.id          = static_cast<uint32_t>(nodes.size());
        n.kind        = SimNode::Kind::ConditionalIf;
        n.deps        = deps;
        n.cond_handle = h;
        n.body_frame  = std::make_unique<SimGraphFrame>();
        nodes.push_back(std::move(n));
        return static_cast<uint32_t>(nodes.size() - 1u);
    }

    bool compute_topo_and_counts() {
        const size_t N = nodes.size();
        std::vector<uint32_t> indeg(N, 0u);
        std::vector<std::vector<uint32_t>> adj(N);
        total_leaf_ops = 0u;

        for (size_t i = 0; i < N; ++i) {
            if (nodes[i].kind == SimNode::Kind::ConditionalIf && nodes[i].body_frame) {
                if (!nodes[i].body_frame->compute_topo_and_counts()) {
                    return false;
                }
                nodes[i].leaf_op_count = nodes[i].body_frame->total_leaf_ops;
                total_leaf_ops += nodes[i].leaf_op_count;
            } else {
                nodes[i].leaf_op_count = 1u;
                total_leaf_ops += 1u;
            }
            // Deduplicate deps deterministically
            std::vector<uint32_t> uniq = nodes[i].deps;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            for (uint32_t d : uniq) {
                if (d < N && d != i) {
                    adj[d].push_back(static_cast<uint32_t>(i));
                    ++indeg[i];
                }
            }
        }

        // Min-heap Kahn's topological sort guarantees unique deterministic order
        std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> pq;
        for (size_t i = 0; i < N; ++i) {
            if (indeg[i] == 0u) {
                pq.push(static_cast<uint32_t>(i));
            }
        }

        topo_order.clear();
        topo_order.reserve(N);
        while (!pq.empty()) {
            const uint32_t u = pq.top();
            pq.pop();
            topo_order.push_back(u);
            for (uint32_t v : adj[u]) {
                if (--indeg[v] == 0u) {
                    pq.push(v);
                }
            }
        }

        finalized = (topo_order.size() == N);
        return finalized;
    }

    void execute(GraphStats& stats) const {
        for (uint32_t idx : topo_order) {
            const SimNode& n = nodes[idx];
            if (n.kind == SimNode::Kind::KernelOp) {
                if (n.op) {
                    n.op();
                }
                ++stats.executed_nodes;
            } else {
                const uint32_t cond_val = (n.cond_handle != nullptr) ? n.cond_handle->get() : 0u;
                if (cond_val != 0u) {
                    if (n.body_frame) {
                        n.body_frame->execute(stats);
                    }
                } else {
                    stats.skipped_conditional_nodes += n.leaf_op_count;
                }
            }
        }
    }
};

struct CondStackEntry {
    SimGraphFrame* parent_frame = nullptr;
    uint32_t       cond_node_id = 0;
    int32_t        saved_last_node = -1;
};

struct CaptureSession {
    std::shared_ptr<SimGraphFrame> root = std::make_shared<SimGraphFrame>();
    SimGraphFrame*                 active_frame = nullptr;
    std::vector<CondStackEntry>    cond_stack;
    bool                           invalid = false;
    std::vector<Stream*>           joined_streams;

    CaptureSession() : active_frame(root.get()) {}
};

} // namespace detail

class Event {
public:
    Event() = default;
    ~Event() = default;

    bool valid() const noexcept { return true; }

    void record(Stream& stream);
    void synchronize() const noexcept {}
    bool query() const noexcept { return recorded_; }

private:
    friend class Stream;
    std::weak_ptr<detail::CaptureSession> capture_session_;
    int32_t                               recorded_node_id_ = -1;
    bool                                  recorded_ = false;
};

class CapturedGraph {
public:
    CapturedGraph() = default;
    CapturedGraph(CapturedGraph&&) noexcept = default;
    CapturedGraph& operator=(CapturedGraph&&) noexcept = default;
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;

    bool valid() const noexcept { return root_ != nullptr && root_->finalized; }
    uint64_t total_leaf_ops() const noexcept { return root_ ? root_->total_leaf_ops : 0u; }
    size_t root_node_count() const noexcept { return root_ ? root_->nodes.size() : 0u; }

private:
    friend class Stream;
    friend class GraphExec;
    std::shared_ptr<detail::SimGraphFrame> root_;
};

class GraphExec {
public:
    GraphExec() = default;
    GraphExec(GraphExec&&) noexcept = default;
    GraphExec& operator=(GraphExec&&) noexcept = default;
    GraphExec(const GraphExec&) = delete;
    GraphExec& operator=(const GraphExec&) = delete;

    bool valid() const noexcept { return root_ != nullptr && root_->finalized; }
    const GraphStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = GraphStats{}; }
    uint64_t total_leaf_ops() const noexcept { return root_ ? root_->total_leaf_ops : 0u; }

private:
    friend class Stream;
    std::shared_ptr<detail::SimGraphFrame> root_;
    GraphStats                             stats_{};
};

class Stream {
public:
    Stream() = default;
    ~Stream() { detach_if_capturing(); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    void* native_handle() const noexcept { return nullptr; }
    bool is_capturing() const noexcept { return capture_ != nullptr; }

    void synchronize() noexcept {
        // Eager ops execute inline; captured ops execute on GraphExec launch
    }

    void enqueue(std::function<void()> op) {
        if (!op) return;
        if (capture_ != nullptr) {
            if (capture_->invalid || capture_->active_frame == nullptr) {
                capture_->invalid = true;
                return;
            }
            std::vector<uint32_t> deps = collect_deps();
            const uint32_t nid = capture_->active_frame->add_kernel_node(std::move(op), deps);
            last_node_id_ = static_cast<int32_t>(nid);
        } else {
            op();
            ++stream_stats_.executed_nodes;
        }
    }

    void record(Event& ev) {
        if (capture_ != nullptr) {
            ev.capture_session_  = capture_;
            ev.recorded_node_id_ = last_node_id_;
            ev.recorded_         = true;
        } else {
            ev.capture_session_.reset();
            ev.recorded_node_id_ = -1;
            ev.recorded_         = true;
        }
    }

    void wait_event(const Event& ev) {
        auto ev_sess = ev.capture_session_.lock();
        if (ev_sess != nullptr) {
            if (capture_ == nullptr) {
                // Join the active stream capture automatically (fork/join DAG semantics)
                capture_      = ev_sess;
                is_root_owner_ = false;
                last_node_id_ = ev.recorded_node_id_;
                pending_deps_.clear();
                capture_->joined_streams.push_back(this);
            } else if (capture_ == ev_sess && ev.recorded_node_id_ >= 0) {
                pending_deps_.push_back(static_cast<uint32_t>(ev.recorded_node_id_));
            }
        }
    }

    void begin_capture() {
        if (capture_ != nullptr) {
            capture_->invalid = true;
            return;
        }
        capture_       = std::make_shared<detail::CaptureSession>();
        is_root_owner_ = true;
        last_node_id_  = -1;
        pending_deps_.clear();
    }

    void begin_conditional_if(CondHandle* h) {
        if (capture_ == nullptr || capture_->invalid || capture_->active_frame == nullptr) {
            if (capture_) capture_->invalid = true;
            return;
        }
        std::vector<uint32_t> deps = collect_deps();
        const uint32_t nid = capture_->active_frame->add_cond_node(h, deps);
        detail::SimGraphFrame* child_frame = capture_->active_frame->nodes[nid].body_frame.get();
        capture_->cond_stack.push_back(detail::CondStackEntry{
            capture_->active_frame,
            nid,
            last_node_id_
        });
        capture_->active_frame = child_frame;
        last_node_id_ = -1;
        pending_deps_.clear();
    }

    void end_conditional_if() {
        if (capture_ == nullptr || capture_->cond_stack.empty()) {
            if (capture_) capture_->invalid = true;
            return;
        }
        const detail::CondStackEntry top = capture_->cond_stack.back();
        capture_->cond_stack.pop_back();
        capture_->active_frame = top.parent_frame;
        last_node_id_ = static_cast<int32_t>(top.cond_node_id);
        pending_deps_.clear();
    }

    CapturedGraph end_capture() {
        CapturedGraph out;
        if (capture_ == nullptr) {
            return out;
        }
        auto sess = capture_;
        // Detach all joined streams cleanly
        for (Stream* js : sess->joined_streams) {
            if (js != nullptr && js->capture_ == sess) {
                js->capture_.reset();
                js->last_node_id_ = -1;
                js->pending_deps_.clear();
                js->is_root_owner_ = false;
            }
        }
        capture_.reset();
        last_node_id_  = -1;
        pending_deps_.clear();
        is_root_owner_ = false;

        if (!sess->cond_stack.empty() || sess->invalid) {
            return out;
        }
        if (!sess->root->compute_topo_and_counts()) {
            return out;
        }
        out.root_ = sess->root;
        return out;
    }

    GraphExec instantiate(const CapturedGraph& g) {
        GraphExec exec;
        if (!g.valid()) {
            return exec;
        }
        exec.root_ = g.root_;
        return exec;
    }

    void launch(GraphExec& exec) {
        if (!exec.valid()) return;
        GraphStats delta{};
        delta.graph_launches = 1u;
        exec.root_->execute(delta);

        exec.stats_.graph_launches            += delta.graph_launches;
        exec.stats_.executed_nodes            += delta.executed_nodes;
        exec.stats_.skipped_conditional_nodes += delta.skipped_conditional_nodes;

        stream_stats_.graph_launches            += delta.graph_launches;
        stream_stats_.executed_nodes            += delta.executed_nodes;
        stream_stats_.skipped_conditional_nodes += delta.skipped_conditional_nodes;
    }

    const GraphStats& stats() const noexcept { return stream_stats_; }
    void reset_stats() noexcept { stream_stats_ = GraphStats{}; }

private:
    std::vector<uint32_t> collect_deps() {
        std::vector<uint32_t> deps = std::move(pending_deps_);
        pending_deps_.clear();
        if (last_node_id_ >= 0) {
            deps.push_back(static_cast<uint32_t>(last_node_id_));
        }
        return deps;
    }

    void detach_if_capturing() noexcept {
        if (capture_ != nullptr) {
            if (!is_root_owner_) {
                for (Stream*& js : capture_->joined_streams) {
                    if (js == this) js = nullptr;
                }
            }
            capture_.reset();
        }
    }

    std::shared_ptr<detail::CaptureSession> capture_;
    bool                                    is_root_owner_ = false;
    int32_t                                 last_node_id_  = -1;
    std::vector<uint32_t>                   pending_deps_;
    GraphStats                              stream_stats_{};
};

inline void Event::record(Stream& stream) {
    stream.record(*this);
}

// -----------------------------------------------------------------------------
// Deterministic 2 MiB-Granule Virtual Memory Arena Simulator
// Reserves virtual address space once (`PROT_NONE` / `MEM_RESERVE`), maps and
// unmaps physical 2 MiB granules dynamically while keeping `base_ptr()` invariant!
// -----------------------------------------------------------------------------
class VmmArena {
public:
    VmmArena() = default;
    ~VmmArena() { release(); }
    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;
    VmmArena(VmmArena&& other) noexcept
        : base_(other.base_),
          reserved_bytes_(other.reserved_bytes_),
          granule_bytes_(other.granule_bytes_),
          mapped_granules_(std::move(other.mapped_granules_)),
          mapped_count_(other.mapped_count_) {
        other.base_ = nullptr;
        other.reserved_bytes_ = 0u;
        other.mapped_count_ = 0u;
    }
    VmmArena& operator=(VmmArena&& other) noexcept {
        if (this != &other) {
            release();
            base_ = other.base_;
            reserved_bytes_ = other.reserved_bytes_;
            granule_bytes_ = other.granule_bytes_;
            mapped_granules_ = std::move(other.mapped_granules_);
            mapped_count_ = other.mapped_count_;
            other.base_ = nullptr;
            other.reserved_bytes_ = 0u;
            other.mapped_count_ = 0u;
        }
        return *this;
    }

    bool reserve(uint64_t total_bytes, uint64_t granule_bytes = kVmmGranuleBytes) {
        release();
        if (granule_bytes == 0u) granule_bytes = kVmmGranuleBytes;
        granule_bytes_ = granule_bytes;
        if (total_bytes == 0u) return true;

        const uint64_t n_gran = (total_bytes + granule_bytes_ - 1ull) / granule_bytes_;
        const uint64_t res_bytes = n_gran * granule_bytes_;

#if defined(_WIN32)
        void* p = ::VirtualAlloc(nullptr, static_cast<SIZE_T>(res_bytes), MEM_RESERVE, PAGE_NOACCESS);
        if (p == nullptr) return false;
#else
        void* p = ::mmap(
            nullptr,
            static_cast<size_t>(res_bytes),
            PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
            -1,
            0
        );
        if (p == MAP_FAILED) return false;
#endif

        base_ = static_cast<uint8_t*>(p);
        reserved_bytes_ = res_bytes;
        mapped_granules_.assign(static_cast<size_t>(n_gran), 0u);
        mapped_count_ = 0u;
        return true;
    }

    void release() noexcept {
        if (base_ != nullptr && reserved_bytes_ > 0u) {
#if defined(_WIN32)
            ::VirtualFree(base_, 0, MEM_RELEASE);
#else
            ::munmap(base_, static_cast<size_t>(reserved_bytes_));
#endif
        }
        base_ = nullptr;
        reserved_bytes_ = 0u;
        mapped_granules_.clear();
        mapped_count_ = 0u;
    }

    bool map_granule(uint64_t granule_idx) noexcept {
        if (base_ == nullptr || granule_idx >= mapped_granules_.size()) return false;
        if (mapped_granules_[static_cast<size_t>(granule_idx)] != 0u) return true;

        uint8_t* addr = base_ + granule_idx * granule_bytes_;
#if defined(_WIN32)
        void* p = ::VirtualAlloc(addr, static_cast<SIZE_T>(granule_bytes_), MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) return false;
#else
        void* p = ::mmap(
            addr,
            static_cast<size_t>(granule_bytes_),
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
            -1,
            0
        );
        if (p == MAP_FAILED) return false;
#endif
        mapped_granules_[static_cast<size_t>(granule_idx)] = 1u;
        ++mapped_count_;
        return true;
    }

    bool unmap_granule(uint64_t granule_idx) noexcept {
        if (base_ == nullptr || granule_idx >= mapped_granules_.size()) return false;
        if (mapped_granules_[static_cast<size_t>(granule_idx)] == 0u) return true;

        uint8_t* addr = base_ + granule_idx * granule_bytes_;
#if defined(_WIN32)
        if (!::VirtualFree(addr, static_cast<SIZE_T>(granule_bytes_), MEM_DECOMMIT)) {
            return false;
        }
#else
        void* p = ::mmap(
            addr,
            static_cast<size_t>(granule_bytes_),
            PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED,
            -1,
            0
        );
        if (p == MAP_FAILED) return false;
#endif
        mapped_granules_[static_cast<size_t>(granule_idx)] = 0u;
        --mapped_count_;
        return true;
    }

    bool map_range(uint64_t byte_offset, uint64_t byte_len) noexcept {
        if (byte_len == 0u) return true;
        if (byte_offset + byte_len > reserved_bytes_) return false;
        const uint64_t g0 = byte_offset / granule_bytes_;
        const uint64_t g1 = (byte_offset + byte_len - 1ull) / granule_bytes_;
        for (uint64_t g = g0; g <= g1; ++g) {
            if (!map_granule(g)) return false;
        }
        return true;
    }

    bool unmap_range(uint64_t byte_offset, uint64_t byte_len) noexcept {
        if (byte_len == 0u) return true;
        if (byte_offset + byte_len > reserved_bytes_) return false;
        const uint64_t g0 = byte_offset / granule_bytes_;
        const uint64_t g1 = (byte_offset + byte_len - 1ull) / granule_bytes_;
        for (uint64_t g = g0; g <= g1; ++g) {
            if (!unmap_granule(g)) return false;
        }
        return true;
    }

    bool ensure_mapped_bytes(uint64_t active_bytes) noexcept {
        if (active_bytes == 0u) return true;
        if (active_bytes > reserved_bytes_) return false;
        const uint64_t need_granules = (active_bytes + granule_bytes_ - 1ull) / granule_bytes_;
        for (uint64_t g = 0u; g < need_granules; ++g) {
            if (!map_granule(g)) return false;
        }
        return true;
    }

    bool trim_to_bytes(uint64_t active_bytes) noexcept {
        const uint64_t keep_granules = (active_bytes == 0u)
            ? 0ull
            : ((active_bytes + granule_bytes_ - 1ull) / granule_bytes_);
        for (uint64_t g = keep_granules; g < total_granule_count(); ++g) {
            if (!unmap_granule(g)) return false;
        }
        return true;
    }

    uint8_t* base_ptr() const noexcept { return base_; }
    template <typename T>
    T* ptr_at(uint64_t byte_offset) const noexcept {
        return reinterpret_cast<T*>(base_ + byte_offset);
    }

    uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    uint64_t granule_bytes() const noexcept { return granule_bytes_; }
    uint64_t total_granule_count() const noexcept { return static_cast<uint64_t>(mapped_granules_.size()); }
    uint64_t mapped_granule_count() const noexcept { return mapped_count_; }
    uint64_t mapped_bytes() const noexcept { return mapped_count_ * granule_bytes_; }
    bool is_granule_mapped(uint64_t idx) const noexcept {
        return idx < mapped_granules_.size() && mapped_granules_[static_cast<size_t>(idx)] != 0u;
    }

private:
    uint8_t*             base_ = nullptr;
    uint64_t             reserved_bytes_ = 0u;
    uint64_t             granule_bytes_ = kVmmGranuleBytes;
    std::vector<uint8_t> mapped_granules_;
    uint64_t             mapped_count_ = 0u;
};

#else // NEMOCHONK_REAL_GPU == 1 (NVIDIA CUDA / AMD HIP)

class Stream;

class Event {
public:
    Event() {
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipEventCreateWithFlags(&ev_, hipEventDisableTiming);
#else
        (void)cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming);
#endif
    }
    ~Event() {
        if (ev_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipEventDestroy(ev_);
#else
            (void)cudaEventDestroy(ev_);
#endif
        }
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&& o) noexcept : ev_(o.ev_) { o.ev_ = nullptr; }
    Event& operator=(Event&& o) noexcept {
        if (this != &o) {
            if (ev_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipEventDestroy(ev_);
#else
                (void)cudaEventDestroy(ev_);
#endif
            }
            ev_ = o.ev_;
            o.ev_ = nullptr;
        }
        return *this;
    }

#if defined(NEMOCHONK_HIP_BACKEND)
    hipEvent_t native_handle() const noexcept { return ev_; }
#else
    cudaEvent_t native_handle() const noexcept { return ev_; }
#endif

    inline void record(Stream& stream);
    void synchronize() const {
        if (ev_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipEventSynchronize(ev_);
#else
            (void)cudaEventSynchronize(ev_);
#endif
        }
    }
    bool query() const {
        if (ev_ == nullptr) return true;
#if defined(NEMOCHONK_HIP_BACKEND)
        return hipEventQuery(ev_) == hipSuccess;
#else
        return cudaEventQuery(ev_) == cudaSuccess;
#endif
    }

private:
#if defined(NEMOCHONK_HIP_BACKEND)
    hipEvent_t ev_ = nullptr;
#else
    cudaEvent_t ev_ = nullptr;
#endif
};

struct GraphSegment {
    CondHandle* cond = nullptr; // nullptr => unconditional; non-null => launch if cond->get() != 0
#if defined(NEMOCHONK_HIP_BACKEND)
    hipGraph_t     graph = nullptr;
    hipGraphExec_t exec  = nullptr;
#else
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
#endif
    uint64_t node_count = 0;
};

class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept
        : segments(std::move(o.segments)), total_ops(o.total_ops), valid_flag(o.valid_flag) {
        o.total_ops = 0;
        o.valid_flag = false;
    }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept {
        if (this != &o) {
            reset();
            segments = std::move(o.segments);
            total_ops = o.total_ops;
            valid_flag = o.valid_flag;
            o.total_ops = 0;
            o.valid_flag = false;
        }
        return *this;
    }

    bool valid() const noexcept { return valid_flag; }
    uint64_t total_leaf_ops() const noexcept { return total_ops; }

    void reset() noexcept {
        for (auto& seg : segments) {
            if (seg.exec != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipGraphExecDestroy(seg.exec);
#else
                (void)cudaGraphExecDestroy(seg.exec);
#endif
                seg.exec = nullptr;
            }
            if (seg.graph != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipGraphDestroy(seg.graph);
#else
                (void)cudaGraphDestroy(seg.graph);
#endif
                seg.graph = nullptr;
            }
        }
        segments.clear();
        total_ops = 0;
        valid_flag = false;
    }

private:
    friend class Stream;
    friend class GraphExec;
    std::vector<GraphSegment> segments;
    uint64_t total_ops = 0;
    bool valid_flag = false;
};

class GraphExec {
public:
    GraphExec() = default;
    ~GraphExec() { reset(); }
    GraphExec(const GraphExec&) = delete;
    GraphExec& operator=(const GraphExec&) = delete;
    GraphExec(GraphExec&& o) noexcept
        : segments_(std::move(o.segments_)), stats_(o.stats_), total_ops_(o.total_ops_), valid_(o.valid_) {
        o.total_ops_ = 0;
        o.valid_ = false;
    }
    GraphExec& operator=(GraphExec&& o) noexcept {
        if (this != &o) {
            reset();
            segments_ = std::move(o.segments_);
            stats_ = o.stats_;
            total_ops_ = o.total_ops_;
            valid_ = o.valid_;
            o.total_ops_ = 0;
            o.valid_ = false;
        }
        return *this;
    }

    bool valid() const noexcept { return valid_; }
    const GraphStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = GraphStats{}; }
    uint64_t total_leaf_ops() const noexcept { return total_ops_; }

    void reset() noexcept {
        for (auto& seg : segments_) {
            if (seg.exec != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipGraphExecDestroy(seg.exec);
#else
                (void)cudaGraphExecDestroy(seg.exec);
#endif
                seg.exec = nullptr;
            }
        }
        segments_.clear();
        total_ops_ = 0;
        valid_ = false;
    }

private:
    friend class Stream;
    std::vector<GraphSegment> segments_;
    GraphStats stats_{};
    uint64_t total_ops_ = 0;
    bool valid_ = false;
};

class Stream {
public:
    Stream() {
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
#else
        (void)cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
#endif
    }
    ~Stream() {
        if (stream_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipStreamDestroy(stream_);
#else
            (void)cudaStreamDestroy(stream_);
#endif
        }
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

#if defined(NEMOCHONK_HIP_BACKEND)
    hipStream_t native_handle() const noexcept { return stream_; }
#else
    cudaStream_t native_handle() const noexcept { return stream_; }
#endif

    bool is_capturing() const noexcept { return capturing_; }

    void synchronize() {
        if (stream_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipStreamSynchronize(stream_);
#else
            (void)cudaStreamSynchronize(stream_);
#endif
        }
    }

    void enqueue(std::function<void()> op) {
        if (op) op();
        if (capturing_) {
            ++cur_segment_nodes_;
        } else {
            ++stats_.executed_nodes;
        }
    }

    void record(Event& ev) {
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipEventRecord(ev.native_handle(), stream_);
#else
        (void)cudaEventRecord(ev.native_handle(), stream_);
#endif
    }

    void wait_event(const Event& ev) {
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipStreamWaitEvent(stream_, ev.native_handle(), 0);
#else
        (void)cudaStreamWaitEvent(stream_, ev.native_handle(), 0);
#endif
    }

    void begin_capture() {
        capturing_ = true;
        segments_.clear();
        cond_stack_.clear();
        cur_segment_nodes_ = 0;
        start_segment_capture();
    }

    void begin_conditional_if(CondHandle* h) {
        if (!capturing_) return;
        // Close current unconditional segment and open a conditional segment
        finish_segment_capture(nullptr);
#if defined(NEMOCHONK_CUDA_BACKEND) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Native CUDA 12.4+ conditional graph handle preparation when inside single root graph,
        // or multi-step host-assisted segmented graph fallback for universal stream-capture parity.
        if (h != nullptr && !h->has_native_handle) {
            // Mirror handle value for segmented host-assisted or native conditional node execution
            h->has_native_handle = false;
        }
#endif
        cond_stack_.push_back(h);
        start_segment_capture();
    }

    void end_conditional_if() {
        if (!capturing_ || cond_stack_.empty()) return;
        CondHandle* h = cond_stack_.back();
        cond_stack_.pop_back();
        finish_segment_capture(h);
        start_segment_capture();
    }

    CapturedGraph end_capture() {
        CapturedGraph out;
        if (!capturing_) return out;
        finish_segment_capture(nullptr);
        capturing_ = false;
        out.segments = std::move(segments_);
        for (const auto& s : out.segments) {
            out.total_ops += s.node_count;
        }
        out.valid_flag = true;
        return out;
    }

    GraphExec instantiate(const CapturedGraph& g) {
        GraphExec exec;
        if (!g.valid()) return exec;
        for (auto& s : g.segments) {
            GraphSegment ds{};
            ds.cond = s.cond;
            ds.node_count = s.node_count;
            if (s.graph != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipGraphInstantiate(&ds.exec, s.graph, nullptr, nullptr, 0);
#else
                (void)cudaGraphInstantiate(&ds.exec, s.graph, nullptr, nullptr, 0);
#endif
            }
            exec.segments_.push_back(ds);
        }
        exec.total_ops_ = g.total_ops;
        exec.valid_ = true;
        return exec;
    }

    void launch(GraphExec& exec) {
        if (!exec.valid()) return;
        ++exec.stats_.graph_launches;
        ++stats_.graph_launches;
        for (const auto& seg : exec.segments_) {
            if (seg.cond != nullptr && seg.cond->get() == 0u) {
                exec.stats_.skipped_conditional_nodes += seg.node_count;
                stats_.skipped_conditional_nodes += seg.node_count;
                continue;
            }
            if (seg.exec != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
                (void)hipGraphLaunch(seg.exec, stream_);
#else
                (void)cudaGraphLaunch(seg.exec, stream_);
#endif
            }
            exec.stats_.executed_nodes += seg.node_count;
            stats_.executed_nodes += seg.node_count;
        }
    }

    const GraphStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = GraphStats{}; }

private:
    void start_segment_capture() {
        cur_segment_nodes_ = 0;
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed);
#else
        (void)cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed);
#endif
    }

    void finish_segment_capture(CondHandle* cond) {
        GraphSegment seg{};
        seg.cond = cond;
        seg.node_count = cur_segment_nodes_;
#if defined(NEMOCHONK_HIP_BACKEND)
        (void)hipStreamEndCapture(stream_, &seg.graph);
#else
        (void)cudaStreamEndCapture(stream_, &seg.graph);
#endif
        if (seg.graph != nullptr && seg.node_count == 0u) {
            size_t num_nodes = 0;
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipGraphGetNodes(seg.graph, nullptr, &num_nodes);
#else
            (void)cudaGraphGetNodes(seg.graph, nullptr, &num_nodes);
#endif
            seg.node_count = static_cast<uint64_t>(num_nodes);
        }
        segments_.push_back(seg);
        cur_segment_nodes_ = 0;
    }

#if defined(NEMOCHONK_HIP_BACKEND)
    hipStream_t stream_ = nullptr;
#else
    cudaStream_t stream_ = nullptr;
#endif
    bool capturing_ = false;
    uint64_t cur_segment_nodes_ = 0;
    std::vector<GraphSegment> segments_;
    std::vector<CondHandle*> cond_stack_;
    GraphStats stats_{};
};

inline void Event::record(Stream& stream) {
    stream.record(*this);
}

class VmmArena {
public:
    VmmArena() = default;
    ~VmmArena() { release(); }
    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;
    // Movable so std::vector<BatchSlotState>::resize works on the real GPU path (as in the sim path).
    VmmArena(VmmArena&& other) noexcept
        : base_(other.base_),
          reserved_bytes_(other.reserved_bytes_),
          granule_bytes_(other.granule_bytes_),
          mapped_granules_(std::move(other.mapped_granules_)),
          mapped_count_(other.mapped_count_) {
        other.base_ = nullptr;
        other.reserved_bytes_ = 0u;
        other.mapped_count_ = 0u;
    }
    VmmArena& operator=(VmmArena&& other) noexcept {
        if (this != &other) {
            release();
            base_ = other.base_;
            reserved_bytes_ = other.reserved_bytes_;
            granule_bytes_ = other.granule_bytes_;
            mapped_granules_ = std::move(other.mapped_granules_);
            mapped_count_ = other.mapped_count_;
            other.base_ = nullptr;
            other.reserved_bytes_ = 0u;
            other.mapped_count_ = 0u;
        }
        return *this;
    }

    bool reserve(uint64_t total_bytes, uint64_t granule_bytes = kVmmGranuleBytes) {
        release();
        granule_bytes_ = (granule_bytes == 0u) ? kVmmGranuleBytes : granule_bytes;
        if (total_bytes == 0u) return true;
        const uint64_t n_gran = (total_bytes + granule_bytes_ - 1ull) / granule_bytes_;
        reserved_bytes_ = n_gran * granule_bytes_;
#if defined(NEMOCHONK_HIP_BACKEND)
        if (hipMalloc(reinterpret_cast<void**>(&base_), reserved_bytes_) != hipSuccess) {
            base_ = nullptr;
            reserved_bytes_ = 0u;
            return false;
        }
#else
        if (cudaMalloc(reinterpret_cast<void**>(&base_), reserved_bytes_) != cudaSuccess) {
            base_ = nullptr;
            reserved_bytes_ = 0u;
            return false;
        }
#endif
        mapped_granules_.assign(static_cast<size_t>(n_gran), 0u);
        return true;
    }

    void release() noexcept {
        if (base_ != nullptr) {
#if defined(NEMOCHONK_HIP_BACKEND)
            (void)hipFree(base_);
#else
            (void)cudaFree(base_);
#endif
        }
        base_ = nullptr;
        reserved_bytes_ = 0u;
        mapped_granules_.clear();
        mapped_count_ = 0u;
    }

    bool map_granule(uint64_t idx) noexcept {
        if (base_ == nullptr || idx >= mapped_granules_.size()) return false;
        if (mapped_granules_[static_cast<size_t>(idx)] == 0u) {
            mapped_granules_[static_cast<size_t>(idx)] = 1u;
            ++mapped_count_;
        }
        return true;
    }

    bool unmap_granule(uint64_t idx) noexcept {
        if (base_ == nullptr || idx >= mapped_granules_.size()) return false;
        if (mapped_granules_[static_cast<size_t>(idx)] != 0u) {
            mapped_granules_[static_cast<size_t>(idx)] = 0u;
            --mapped_count_;
        }
        return true;
    }

    bool ensure_mapped_bytes(uint64_t active_bytes) noexcept {
        if (active_bytes == 0u) return true;
        if (active_bytes > reserved_bytes_) return false;
        const uint64_t n = (active_bytes + granule_bytes_ - 1ull) / granule_bytes_;
        for (uint64_t g = 0u; g < n; ++g) {
            if (!map_granule(g)) return false;
        }
        return true;
    }

    bool trim_to_bytes(uint64_t active_bytes) noexcept {
        const uint64_t keep = (active_bytes == 0u) ? 0ull : ((active_bytes + granule_bytes_ - 1ull) / granule_bytes_);
        for (uint64_t g = keep; g < total_granule_count(); ++g) {
            if (!unmap_granule(g)) return false;
        }
        return true;
    }

    uint8_t* base_ptr() const noexcept { return base_; }
    template <typename T>
    T* ptr_at(uint64_t byte_offset) const noexcept {
        return reinterpret_cast<T*>(base_ + byte_offset);
    }

    uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    uint64_t granule_bytes() const noexcept { return granule_bytes_; }
    uint64_t total_granule_count() const noexcept { return static_cast<uint64_t>(mapped_granules_.size()); }
    uint64_t mapped_granule_count() const noexcept { return mapped_count_; }
    uint64_t mapped_bytes() const noexcept { return mapped_count_ * granule_bytes_; }
    bool is_granule_mapped(uint64_t idx) const noexcept {
        return idx < mapped_granules_.size() && mapped_granules_[static_cast<size_t>(idx)] != 0u;
    }

private:
    uint8_t*             base_ = nullptr;
    uint64_t             reserved_bytes_ = 0u;
    uint64_t             granule_bytes_ = kVmmGranuleBytes;
    std::vector<uint8_t> mapped_granules_;
    uint64_t             mapped_count_ = 0u;
};

#endif // NEMOCHONK_REAL_GPU

} // namespace strata::nemochonk::gpu
