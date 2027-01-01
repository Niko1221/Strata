// include/strata/core/tp2_comm.hpp - Cleanroom 2-GPU Tensor Parallelism (TP=2) communicator & helpers for q4_lite.
// Compiled and linked ONLY when STRATA_Q4_LITE is active on CUDA (zero impact on flash_next or other engines).
#pragma once

#include "strata/core/geometry.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace strata::core {

/// Tensor-parallel sharding descriptor for q4_lite weights and layers.
struct Tp2Shard {
    int rank = -1;   ///< -1 = disabled (1-GPU), 0 or 1 = TP=2 rank
    int world = 1;   ///< 1 = disabled, 2 = TP=2
    bool active() const noexcept { return world == 2 && (rank == 0 || rank == 1); }
};

/// Construct the local per-rank ModelGeometry for TP=2 on q4_lite:
/// halves GDN heads (16->8 k, 32->16 v), QSA heads (16->8 q, 2->1 kv), and shared expert FFN (512->256),
/// while replicating hidden dim (2048), hyper-connections (hc=4, hc_lr=256), QSA indexer, and routed expert dims.
inline ModelGeometry make_tp2_geometry(const ModelGeometry& full) noexcept {
    ModelGeometry g = full;
    g.ssm_k_heads = full.ssm_k_heads / 2;
    g.ssm_v_heads = full.ssm_v_heads / 2;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.n_head = full.n_head / 2;
    g.n_head_kv = full.n_head_kv / 2;
    g.n_ff_shexp = full.n_ff_shexp / 2;
    return g;
}

/// Check whether two visible CUDA devices qualify for TP=2 (matched SM architecture,
/// VRAM ratio >= 0.85, neither integrated). Returns false + human-readable reason on mismatch.
bool tp2_gpus_matched(int dev0, int dev1, std::string& reason);

/// Check whether two visible CUDA devices qualify for AUTOMATIC `--tp auto` activation:
/// requires matched sm_70+ GPUs (excludes Pascal sm_6x) AND verified high-bandwidth direct P2P
/// with native atomics (NVLink/NVSwitch) so auto-TP2 never regresses decode/prefill on PCIe or
/// host-bridged pairs (#12807, #12824). Explicit `--tp 2` still overrides on any 2 CUDA GPUs.
bool tp2_auto_eligible(int dev0, int dev1, std::string& reason);

/// Cleanroom 2-GPU AllReduce communicator for TP=2 (CUDA):
/// - kPeer: direct peer-VRAM receiver mailbox + local-VRAM flag spin (Linux NVLink / PCIe P2P),
///          verified at startup with a real cross-GPU loopback test.
/// - kPinned: double-buffered mapped portable pinned host mailbox (Windows WDDM / non-P2P / STRATA_TP_STAGED=1).
/// Both transports are 100% CUDA Graph capturable (monotonic per-rank device sequence counter),
/// use commutative IEEE-754 __fadd_rn so Rank 0 and Rank 1 stay bit-identical across layers,
/// and include a 10s hardware clock64() watchdog.
class Tp2Comm {
public:
    enum class Transport : int { None = 0, Peer = 1, Pinned = 2 };

    static constexpr int kMaxGraphRows = 32;
    static constexpr int kMaxGraphCols = 2048;
    static constexpr int kBulkSliceRows = 1024;
    static constexpr int kBulkMaxCols = 2048;

    Tp2Comm() = default;
    ~Tp2Comm();
    Tp2Comm(const Tp2Comm&) = delete;
    Tp2Comm& operator=(const Tp2Comm&) = delete;

    bool init(int dev0, int dev1, bool force_staged, std::string& err);
    void release();

    bool active() const noexcept { return transport_ != Transport::None; }
    Transport transport() const noexcept { return transport_; }
    const char* transport_name() const noexcept {
        switch (transport_) {
            case Transport::Peer: return "P2P-direct";
            case Transport::Pinned: return "Pinned-host-bridge";
            default: return "none";
        }
    }
    int dev(int rank) const noexcept { return (rank == 0 || rank == 1) ? dev_[rank] : -1; }
    bool p2p() const noexcept { return transport_ == Transport::Peer; }

    /// Graph-capturable in-place FP32 AllReduce for decode/verify windows (n_rows <= kMaxGraphRows, cols <= kMaxGraphCols).
    void allreduce_f32_inplace(int rank, float* d_buf, int n_rows, int cols, void* stream) const;

    /// High-bandwidth bulk in-place FP32 AllReduce for prefill chunks (arbitrary n_rows, cols <= kBulkMaxCols).
    void allreduce_f32_bulk(int rank, float* d_buf, int n_rows, int cols, void* stream) const;

    /// Check hardware watchdog timeout flags on both ranks (safe to call after stream sync).
    bool timed_out() const;

    /// Read total GPU-executed AllReduce kernel count (hardware-incremented on rank 0).
    uint64_t gpu_allreduce_hits() const;
    uint64_t gpu_bulk_hits() const;

    /// Print startup and shutdown zero-env telemetry banners.
    void print_startup_banner(const char* mode_reason) const;
    void print_summary() const;

private:
    bool init_peer(std::string& err);
    bool init_pinned(std::string& err);
    bool verify_loopback(std::string& err);
    void free_buffers();

    int dev_[2] = {-1, -1};
    Transport transport_ = Transport::None;
    uint64_t clock_khz_[2] = {1500000, 1500000};

    // Graph-path mailboxes & flags (2 double-buffered slots per rank)
    float* d_mail_[2][2] = {};         ///< rank r's receive mailbox (readable on dev_[r], writable by dev_[1-r])
    uint32_t* d_flag_[2][2] = {};      ///< rank r's receive flag (readable on dev_[r], writable by dev_[1-r])
    float* peer_mail_[2][2] = {};      ///< pointer dev_[r] uses to WRITE peer's mailbox
    uint32_t* peer_flag_[2][2] = {};   ///< pointer dev_[r] uses to WRITE peer's flag

    // Bulk prefill mailboxes & flags (2 slots per rank)
    float* d_bmail_[2][2] = {};
    uint32_t* d_bflag_[2][2] = {};
    float* peer_bmail_[2][2] = {};
    uint32_t* peer_bflag_[2][2] = {};

    // Per-rank device state (always in dev_[r]'s own VRAM)
    uint32_t* d_seq_[2] = {};          ///< graph AllReduce monotonic seq counter
    uint32_t* d_bseq_[2] = {};         ///< bulk AllReduce monotonic seq counter
    uint32_t* d_timeout_[2] = {};      ///< watchdog timeout flag
    unsigned long long* d_hits_[2] = {};      ///< GPU-side graph AllReduce dispatch counter
    unsigned long long* d_bhits_[2] = {};     ///< GPU-side bulk AllReduce dispatch counter

    // Host pinned backing when Transport::Pinned
    void* h_mail_raw_ = nullptr;
    void* h_flag_raw_ = nullptr;
    void* h_bmail_raw_ = nullptr;
    void* h_bflag_raw_ = nullptr;
};

/// Dedicated persistent worker thread pinned to a CUDA device (avoids per-step thread spawn overhead
/// and ensures Rank 1 runs strictly concurrently with Rank 0 on decode, commit, and prefill).
class Tp2Worker {
public:
    explicit Tp2Worker(int device);
    ~Tp2Worker();
    Tp2Worker(const Tp2Worker&) = delete;
    Tp2Worker& operator=(const Tp2Worker&) = delete;

    /// Submit work asynchronously; caller must call wait() before submitting another job or reading results.
    void submit(std::function<void()> fn);
    void wait();
    /// Run synchronously on the worker thread.
    void run(std::function<void()> fn) { submit(std::move(fn)); wait(); }
    int device() const noexcept { return dev_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int dev_ = -1;
};

}  // namespace strata::core

namespace strata::kernels {

/// Cleanroom EP-2 MoE combine for disjoint GPU hits ONLY (non-owned experts contribute 0.0f):
/// used on Rank 1 ALWAYS, and on Rank 0 when 100% of experts fit across GPU0 U GPU1 (zero-doorbell!).
/// When `sh_g != nullptr`, multiplies `shared` by `sigmoid(sh_g[t])` before adding (deferred LFUSE gate).
void tp2_moe_combine_hits_only(const float* hits, const int32_t* dst, const int32_t* count,
                               const float* weights, const float* shared, const float* sh_g,
                               float* output, int64_t n_embd, int64_t k, int n_tok, void* stream);

/// Cleanroom EP-2 MoE combine for Rank 0 when experts spill beyond combined VRAM:
/// owned VRAM hits come from `hits` (indexed by `dst[0..*count]`), non-hit entries come from `cpu_parts`
/// ONLY when `combined_res[id] < 0` (true global CPU miss; GPU-1 owned experts always contribute 0.0f
/// on Rank 0 even under zero-copy combine or stale `m_ymiss_` slots, fixing #12845).
/// When `sh_g != nullptr`, multiplies `shared` by `sigmoid(sh_g[t])` before adding.
void tp2_moe_combine_rank0_partial(const float* cpu_parts, const float* hits, const int32_t* dst,
                                   const int32_t* count, const float* weights, const float* shared,
                                   const float* sh_g, float* output, int64_t n_embd, int64_t k,
                                   int n_tok, void* stream,
                                   const int32_t* ids = nullptr, const int32_t* combined_res = nullptr,
                                   int64_t n_expert = 0);

}  // namespace strata::kernels
