// SPDX-License-Identifier: MIT
// sy_l0_copy_engine.hpp - Level Zero V2 Async Hardware Copy Engine (`qc`), 512-Slot Raw-GGUF Streaming Ring,
// Layer-Major 32K-128K Superchunk Scheduler, and WDDM-Safe GPU-Side Resident Routing Helper for Hy4.1-Flash SYCL.
//
// Engineering & Windows WDDM guardrails (verified on Arc Pro B70 bmg-g31 NEO 32.0.101.8976):
//   * Uses Level Zero V2 hardware Blitter/Copy Engine (`COPY && !COMPUTE`) wrapped as an in-order SYCL queue `qc`
//     plus optional direct immediate copy list (`direct_l0_memcpy`) bypassing UR overhead.
//   * NEVER uses raw L0 `zeCommandListImmediateAppendCommandListsExp` (WDDM hang) — uses SYCL `command_graph` only.
//   * NEVER uses persistent cross-WG spin-wait atomic barriers (WDDM DEVICE_LOST) — all GPU routing/worklist kernels
//     are non-blocking and recordable directly inside a single continuous SYCL `command_graph`.
//   * Layer-Major Superchunker holds FP16 hidden state `x[N_super, 4*3072]` (768 MiB for 32K tokens, 3.0 GiB for 128K)
//     so every non-VRAM expert is read from RAM/SSD ONCE per superchunk instead of 32x across 128K prompts.
//   * 100% cleanroom Strata implementation; zero compile-time dependency on external Level Zero SDK headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

#include "sy_common.h"

namespace hy4s {
namespace l0v2 {

// -----------------------------------------------------------------------------
// 1. Level Zero V2 Hardware Copy Engine Queue (`qc`) + Windows `direct_l0_memcpy`
// -----------------------------------------------------------------------------
struct CopyEngineInfo {
    bool initialized = false;
    bool using_copy_engine = false;     // true when backed by hardware COPY && !COMPUTE engine
    bool using_direct_l0 = false;       // true when direct immediate L0 copy list is active
    bool l0_v2_detected = false;        // true when UR Level Zero V2 is enabled
    bool loader_ambiguous = false;      // true if dual ze_loader.dll detected on Windows (direct L0 safely disabled)
    int copy_queue_ordinal = -1;
    std::string loader_path;
};

class L0CopyEngine {
public:
    L0CopyEngine() = default;
    ~L0CopyEngine();
    L0CopyEngine(const L0CopyEngine&) = delete;
    L0CopyEngine& operator=(const L0CopyEngine&) = delete;

    // Initialize copy engine bound to `compute_q`'s device & context.
    // Falls back gracefully to a secondary in-order SYCL queue on non-L0 / L0-V1 / Alchemist devices.
    bool init(sycl::queue& compute_q, const char* tag = "hy4flash");
    void shutdown();

    bool active() const { return info_.initialized && copy_q_ != nullptr; }
    const CopyEngineInfo& info() const { return info_; }
    sycl::queue& copy_queue() { return *copy_q_; }

    // Async host->device transfer on the dedicated copy engine queue (returns SYCL event for cross-queue barrier).
    sycl::event memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes);

    // Async device->host transfer on the dedicated copy engine queue.
    sycl::event memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes);

    // Direct Level Zero immediate copy (bypasses UR queue::memcpy overhead on Windows WDDM when active;
    // falls back to copy_q_->memcpy otherwise).
    bool direct_memcpy(void* dst, const void* src, size_t bytes);
    bool direct_sync();

    // Non-blocking GPU-side barrier: makes `compute_q` wait for copy engine event(s) with ZERO host stall!
    static void submit_compute_wait(sycl::queue& compute_q, const sycl::event& ev);
    static void submit_compute_wait(sycl::queue& compute_q, const std::vector<sycl::event>& evs);

private:
    CopyEngineInfo info_{};
    sycl::queue* copy_q_ = nullptr;
    bool owns_copy_q_ = false;
    void* direct_cl_ = nullptr;
    bool direct_async_sync_ = false;
};

// -----------------------------------------------------------------------------
// 2. 512-Slot Async Raw-GGUF Expert Streaming Ring
// -----------------------------------------------------------------------------
struct StreamRingSlot {
    uint8_t* dev_ptr = nullptr;      // device VRAM raw-GGUF blob slot [gate|up|down]
    uint8_t* host_ptr = nullptr;     // pinned host staging mirror (optional, for pageable RAM / SSD staging)
    sycl::event ev_h2d{};            // copy engine completion event
    sycl::event ev_compute{};        // compute queue release event (slot safe to overwrite once complete)
    bool h2d_pending = false;
    bool compute_pending = false;
    int32_t layer_id = -1;
    int32_t expert_id = -1;
};

struct StreamRingStats {
    uint64_t slots_submitted = 0;
    uint64_t bytes_transferred = 0;
    uint64_t ring_wraps = 0;
    uint64_t host_stalls = 0;
};

class ExpertStreamRing {
public:
    static constexpr int kMaxSlots = 512;

    ExpertStreamRing() = default;
    ~ExpertStreamRing();
    ExpertStreamRing(const ExpertStreamRing&) = delete;
    ExpertStreamRing& operator=(const ExpertStreamRing&) = delete;

    // Allocate `num_slots` (clamped to 1..512) of `slot_bytes` (64-byte aligned) in VRAM + optional pinned host mirror.
    // `max_vram_bytes` automatically shrinks `num_slots` if `num_slots * slot_bytes > max_vram_bytes`.
    bool init(sycl::queue& compute_q, L0CopyEngine& engine,
              int desired_slots, size_t slot_bytes, size_t max_vram_bytes,
              bool alloc_pinned_host = true);
    void release();

    bool active() const { return num_slots_ > 0 && dev_arena_ != nullptr; }
    int num_slots() const { return num_slots_; }
    size_t slot_stride() const { return slot_stride_; }
    size_t total_vram_bytes() const { return static_cast<size_t>(num_slots_) * slot_stride_; }

    // Acquire the next circular slot index; waits ONLY on that slot's prior compute consumer (from N slots ago).
    int acquire_next_slot();

    // Access slot metadata and device/host staging pointers.
    StreamRingSlot& slot(int idx) { return slots_[idx]; }
    const StreamRingSlot& slot(int idx) const { return slots_[idx]; }

    // Issue async H2D copy of `bytes` from `src_host` (or slot's pinned `host_ptr` if `src_host == nullptr`) into slot `idx`.
    sycl::event submit_h2d(int idx, const void* src_host, size_t bytes, int layer_id, int expert_id);

    // Enqueue non-blocking GPU barrier on `compute_q` waiting for all slots in `[slot_begin, slot_begin + count)` (mod N).
    void barrier_compute_for_wave(sycl::queue& compute_q, const int* slot_indices, int count);

    // Record compute completion event on all slots used by a finished wave so they can be recycled safely.
    void mark_wave_consumed(const int* slot_indices, int count, const sycl::event& ev_compute);

    // Drain all pending transfers & compute uses.
    void drain();

    const StreamRingStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    sycl::queue* compute_q_ = nullptr;
    L0CopyEngine* engine_ = nullptr;
    int num_slots_ = 0;
    size_t slot_stride_ = 0;
    uint8_t* dev_arena_ = nullptr;
    uint8_t* host_arena_ = nullptr;
    std::vector<StreamRingSlot> slots_;
    int cursor_ = 0;
    StreamRingStats stats_{};
};

// -----------------------------------------------------------------------------
// 3. Layer-Major 32K-128K Superchunk Scheduler (`768 MiB` FP16 `x` @ 32K -> 8x-32x less SSD/PCIe I/O!)
// -----------------------------------------------------------------------------
struct SuperchunkPlan {
    int total_tokens = 0;
    int subchunk_tc = 4096;          // sub-chunk width for attention / dense trunk
    int superchunk_tokens = 4096;    // S * subchunk_tc (e.g., 32768 for S=8, 131072 for S=32)
    int subchunks_per_super = 1;     // S
    int num_superchunks = 1;
    size_t fp16_x_bytes = 0;         // superchunk_tokens * 4 * 3072 * 2 B (768 MiB @ 32K, 3.0 GiB @ 128K)
    size_t q8_z_bytes = 0;           // superchunk_tokens * (1536 + 48*4) B (~62 MiB @ 32K)
    size_t route_bytes = 0;          // superchunk_tokens * 16 * (4 + 4) B (~4 MiB @ 32K)
    size_t total_host_bytes = 0;
    double io_reduction_factor = 1.0; // vs naive chunk-major Tc=4096 streaming
};

// Compute safe Layer-Major superchunk plan respecting available host RAM (keeps >= safety_floor_bytes free!).
SuperchunkPlan plan_layer_major_superchunk(int total_tokens,
                                           int subchunk_tc,
                                           size_t avail_host_ram_bytes,
                                           size_t safety_floor_bytes = (4ull << 30),
                                           int max_superchunk_tokens = 131072);

// Compact expert-major CSR built across ALL tokens of a superchunk (e.g., 32,768 tokens * 16 = 524,288 assignments).
struct SuperchunkLayerCsr {
    int n_tokens = 0;
    int topk = 16;
    int n_experts = 512;
    int total_pairs = 0;
    std::vector<int32_t> offsets;   // [n_experts + 1]
    std::vector<int32_t> ptok;      // [total_pairs] token index in [0..n_tokens)
    std::vector<float> pw;          // [total_pairs] router weight
    std::vector<int32_t> active_experts;
    double mean_ntok_per_active = 0.0;
};

// Build deterministic expert-major CSR across all `n_tokens` tokens of a superchunk.
void build_superchunk_csr(const int32_t* moe_idx, const float* moe_w,
                          int n_tokens, int topk, int n_experts,
                          SuperchunkLayerCsr& out);

// Reusable host backing store for Layer-Major superchunk hidden state & per-layer Q8_1 MoE activations.
struct SuperchunkHostStore {
    std::vector<uint16_t> x_fp16;     // [S_tok][4 * 3072] FP16 residual streams (768 MiB @ 32K)
    std::vector<int8_t> z_q8;         // [S_tok][1536] compact Q8_1 MoE input payload
    std::vector<float> z_dx;          // [S_tok][48] compact Q8_1 MoE input scales
    std::vector<int32_t> moe_idx;     // [S_tok][16] routed expert indices
    std::vector<float> moe_w;         // [S_tok][16] routed expert weights

    bool allocate(int superchunk_tokens, int hc_dim = NHC * HID, int moe_dim = 1536, int topk = 16);
    void release();
    size_t allocated_bytes() const;
};

// -----------------------------------------------------------------------------
// 4. WDDM-Safe GPU-Side Resident Routing & Worklist Helper (Eliminates 41x evw.wait()!)
//    * Strictly non-blocking kernels (ZERO cross-WG spin barriers -> ZERO WDDM DEVICE_LOST!).
//    * Fully recordable inside sycl::ext::oneapi::experimental::command_graph!
// -----------------------------------------------------------------------------

// Per-expert device weight pointer triple (stored in a GPU-resident table [512] per layer).
struct alignas(32) ExpertPtrTriple {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    uint32_t flags;     // bit 0: resident in VRAM / accessible on GPU
    uint32_t pad;
};
static_assert(sizeof(ExpertPtrTriple) == 32, "ExpertPtrTriple must be 32 B");

// Extended deduplicated decode/verify MoE job supporting up to kMaxTokV2 = 8 tokens in ONE wave!
// (128 bytes = 2 Xe2 cache lines; eliminates splitting W=5..8 DFly2.1 verify into two 4-token waves!)
constexpr int kMaxTokV2 = 8;
struct alignas(64) MoeJobV2 {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t ntok;                // 1..8
    int32_t expert_id;           // original expert index in [0..511]
    int32_t tok[kMaxTokV2];      // token indices [0..M-1]
    float p[kMaxTokV2];          // router weights
    int32_t pad[8];              // pad to 128 B
};
static_assert(sizeof(MoeJobV2) == 128, "MoeJobV2 must be 128 B");

// Non-blocking GPU Hy4.1 top-k router (sigmoid + e_score_correction_bias + optional opt-in VRAM route-prior +
// top-K lowest-index tie-break + normalize * scale).
// When route_prior_lambda == 0.0f (default), matches sy_ktest.cpp reference bit-for-bit (0-ULP stock).
// When route_prior_lambda > 0.0f && d_exp_tbl != nullptr, adds +lambda ONLY to finite selection rank of VRAM-resident
// experts (never resurrects -inf masked experts; output weights remain strictly unbiased!). Recordable in command_graph!
void gpu_route_topk_hy4(sycl::queue& q,
                        const float* d_logits,   // [M][E]
                        const float* d_bias,     // [E] or nullptr
                        int32_t* d_idx,          // [M][topk]
                        float* d_w,              // [M][topk]
                        int M, int E, int topk, float route_scale,
                        const ExpertPtrTriple* d_exp_tbl = nullptr,
                        float route_prior_lambda = 0.0f);

struct L0v2DispatchStats {
    uint64_t gpu_router_calls = 0;
    uint64_t gpu_prep_jobs_calls = 0;
    uint64_t gpu_csr_calls = 0;
};
L0v2DispatchStats get_l0v2_stats();
void reset_l0v2_stats();

// Non-blocking GPU resident worklist builder for decode/verify (M = 1..8, topk = 16, E = 512):
// Deduplicates colliding experts across all M tokens in SLM (deterministic ascending expert order!),
// resolves GPU pointers from `d_exp_table[E]`, and writes `d_jobs[0..njobs-1]` + `d_njobs[0]` directly on device!
// ZERO host `evw.wait()` needed when all experts of a layer are GPU-accessible!
void gpu_prep_resident_jobs(sycl::queue& q,
                            const int32_t* d_idx,             // [M][topk]
                            const float* d_w,                 // [M][topk]
                            const ExpertPtrTriple* d_exp_tbl, // [E]
                            MoeJobV2* d_jobs_out,             // [M * topk] capacity
                            int32_t* d_njobs_out,             // [2]: [0] = unique GPU jobs, [1] = miss count
                            int M, int E, int topk);

// Non-blocking GPU prefill CSR builder for 100%-resident prefill layers (T tokens * topk -> expert-sorted offsets, ptok, pw).
// Eliminates host D2H + CPU scatter + H2D sync on resident layers!
void gpu_build_prefill_csr(sycl::queue& q,
                           const int32_t* d_idx,   // [T][topk]
                           const float* d_w,       // [T][topk]
                           int32_t* d_offsets,     // [E + 1]
                           int32_t* d_cursor,      // [E] scratch
                           int32_t* d_ptok,        // [T * topk]
                           float* d_pw,            // [T * topk]
                           int T, int E, int topk);

}  // namespace l0v2
}  // namespace hy4s
