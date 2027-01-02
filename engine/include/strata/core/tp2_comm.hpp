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

/// Parameters beyond sharded ModelGeometry controlling Tp2PrefillQ4::init() per-rank device memory.
struct Tp2PrefillBudgetSpec {
    int64_t max_cells = 0;        ///< SessionState::max_cells (or o.max_context before session init)
    uint64_t max_blob_bytes = 0;  ///< expert_layout().max_blob (16-slot staging buffer)
    bool has_src = true;          ///< true when ExpertSource is non-null (allocates 16 * max_blob staging)
    bool fused = false;           ///< true when STRATA_PREFILL_FUSED device buffers are allocated
    bool q4s_sk = false;          ///< true when Q4S grouped expert scratch is allocated
};

/// Maximum prompt prefill chunk TP=2 allocates: 4096 in --serve, 512 in one-shot CLI.
/// Returns 0 when batched prefill is disabled (requested_chunk <= 0).
inline int64_t tp2_prefill_cap_chunk(int64_t requested_chunk, bool serve) noexcept {
    if (requested_chunk <= 0) return 0;
    const int64_t cap = serve ? int64_t{4096} : int64_t{512};
    return requested_chunk < cap ? requested_chunk : cap;
}

/// Conservative upper-bound sum of per-rank device allocations made by Tp2PrefillQ4::init(chunk) +
/// Gemm::init(), including context-dependent QSA selection scores (`sel_scores`), attention scratch,
/// blob-dependent 16-slot expert staging (`stg_dev`), fused MoE buffers (sized conservatively with
/// 16-row tile granularity), and Q4S scratch. Assumes the 2,051-slot selector width (`idx_topk + idx_blk - 1`).
inline uint64_t tp2_prefill_workspace_bytes(const ModelGeometry& g_local, int64_t chunk,
                                            const Tp2PrefillBudgetSpec& spec) noexcept {
    if (chunk <= 0) return 0;
    const uint64_t T = (uint64_t) chunk;
    const uint64_t N = g_local.n_embd > 0 ? (uint64_t) g_local.n_embd : 0ull;
    const uint64_t HC = g_local.hc > 0 ? (uint64_t) g_local.hc : 0ull;
    const uint64_t D = HC * N;
    const uint64_t LR = g_local.hc_lr > 0 ? (uint64_t) g_local.hc_lr : 0ull;
    const uint64_t C = g_local.ssm_conv_channels > 0 ? (uint64_t) g_local.ssm_conv_channels : 0ull;
    const uint64_t ZV = g_local.ssm_value_dim > 0 ? (uint64_t) g_local.ssm_value_dim : 0ull;
    const uint64_t HV = g_local.ssm_v_heads > 0 ? (uint64_t) g_local.ssm_v_heads : 0ull;
    const uint64_t NH = g_local.n_head > 0 ? (uint64_t) g_local.n_head : 0ull;
    const uint64_t NKV = g_local.n_head_kv > 0 ? (uint64_t) g_local.n_head_kv : 0ull;
    const uint64_t HD = g_local.head_dim > 0 ? (uint64_t) g_local.head_dim : 0ull;
    const uint64_t NE = g_local.n_expert > 0 ? (uint64_t) g_local.n_expert : 0ull;
    const uint64_t KU = g_local.n_expert_used > 0 ? (uint64_t) g_local.n_expert_used : 0ull;
    const uint64_t FF_R = g_local.n_ff > 0 ? (uint64_t) g_local.n_ff : 0ull;
    const uint64_t FF_SH = g_local.n_ff_shexp > 0 ? (uint64_t) g_local.n_ff_shexp : 0ull;
    const uint64_t idx_dim = g_local.idx_key_dim > 0 ? (uint64_t) g_local.idx_key_dim : 0ull;
    const uint64_t idx_qh = g_local.idx_q_heads > 0 ? (uint64_t) g_local.idx_q_heads : 0ull;
    const uint64_t idx_blk = g_local.idx_block > 0 ? (uint64_t) g_local.idx_block : 4ull;
    const uint64_t idx_topk = g_local.idx_top_k > 0 ? (uint64_t) g_local.idx_top_k : 2048ull;
    const uint64_t max_cells = spec.max_cells > 0 ? (uint64_t) spec.max_cells : 0ull;

    const uint64_t cap = idx_topk + idx_blk - 1ull;  // matches selector contract (qsa_selection_width)
    const uint64_t max_blocks = max_cells / idx_blk + 2ull;
    const uint64_t sel_batch = T < 256ull ? T : 256ull;
    const uint64_t attn_batch = T < 128ull ? T : 128ull;
    // qsa_decode_attn_scratch_floats (CHUNK = 64 cells/block)
    const uint64_t attn_chunks = (cap + 63ull) / 64ull;
    const uint64_t attn_sc_floats = attn_batch * (attn_chunks * NH * (HD + 2ull) + 64ull);

    // Gemm::init: 32 MiB workspace + max(C*N, NH*2*HD*N, FF_R*N, N*FF_R) uint16_t scratch
    uint64_t gemm_elems = C * N;
    if (NH * 2ull * HD * N > gemm_elems) gemm_elems = NH * 2ull * HD * N;
    if (FF_R * N > gemm_elems) gemm_elems = FF_R * N;
    const uint64_t gemm_b = (32ull << 20) + gemm_elems * 2ull;

    uint64_t fixed_b =
        gemm_b +
        (D * LR) * 2ull +                    // hc_req8_buf
        (sel_batch * max_blocks) * 4ull +    // sel_scores (scales with max_cells)
        attn_sc_floats * 4ull +              // attn_scratch
        (2ull * FF_R * N) * 2ull +           // dq_gu
        (N * FF_R) * 2ull +                  // dq_d
        D * 4ull;                            // ple_norm
    if (spec.has_src) {
        const uint64_t blob = spec.max_blob_bytes > 256ull ? spec.max_blob_bytes : 256ull;
        fixed_b += 16ull * blob;             // stg_dev
    }

    const uint64_t per_tok_b =
        4ull +                               // tok_dev
        N * 4ull +                           // emb
        D * 4ull +                           // R
        HC * 4ull +                          // grs
        D * 2ull +                           // xn16
        LR * 4ull +                          // lo
        LR * 2ull +                          // lo16
        D * 4ull +                           // gated
        HC * 4ull +                          // inj
        N * 4ull +                           // mixed
        N * 2ull +                           // mixed_bf
        N * 2ull +                           // mixed_h
        N * 4ull +                           // bo
        C * 4ull +                           // qkv
        C * 4ull +                           // hbuf
        ZV * 4ull +                          // z
        2ull * HV * 4ull +                   // ab
        HV * 4ull +                          // gate
        HV * 4ull +                          // beta
        ZV * 4ull +                          // oc
        ZV * 2ull +                          // y_h
        ZV * 2ull +                          // y_bf
        NH * 2ull * HD * 4ull +              // Qf
        NH * HD * 4ull +                     // q
        NKV * HD * 4ull +                    // Kc
        NKV * HD * 4ull +                    // Vc
        idx_dim * 4ull +                     // idx_raw
        idx_qh * idx_dim * 4ull +            // q_idx
        4ull * 4ull +                        // steps_dev (kStepCount = 4)
        cap * 4ull +                         // sel_ids
        NH * HD * 4ull +                     // attn
        NH * HD * 2ull +                     // attn_h
        NH * HD * 2ull +                     // attn_bf
        NE * 4ull +                          // logits
        KU * 4ull +                          // ids_dev
        KU * 4ull +                          // w_dev
        FF_SH * 4ull +                       // sgate
        FF_SH * 4ull +                       // sup
        FF_SH * 2ull +                       // sh_h
        FF_SH * 2ull +                       // sh_bf
        N * 4ull +                           // shared
        4ull +                               // sg
        KU * N * 4ull +                      // Dm
        N * 4ull +                           // xr_f32
        N * 2ull +                           // xr_h
        N * 2ull +                           // xr_bf
        N * 2ull +                           // x_e_h
        N * 2ull +                           // x_e_bf
        FF_R * 4ull +                        // gu_g
        FF_R * 4ull +                        // gu_u
        2ull * FF_R * 4ull +                 // gu_inter
        FF_R * 2ull +                        // h_e_h
        FF_R * 2ull +                        // h_e_bf
        KU * 4ull * 3ull + 4ull;             // ent_tok, tok_off, tok_row, tok_w

    uint64_t total_b = fixed_b + T * per_tok_b + 4ull;  // +1 element of tok_off_dev

    if (spec.fused) {
        // fused::act_bytes (AB = 80 B / 64 elems) + fused::group_bytes (kTileRows = 16) + fz_bounds_dev
        const uint64_t fz_xa = T * (N / 64ull) * 80ull;
        const uint64_t fz_ha = (T * KU) * (FF_R / 64ull) * 80ull;
        const uint64_t tiles_at = (((4ull * NE + 2ull) * 4ull + 15ull) / 16ull) * 16ull;
        const uint64_t fz_scratch = tiles_at + (((T * KU) + 15ull) / 16ull + NE) * 8ull;
        total_b += fz_xa + fz_ha + fz_scratch + (NE + 1ull) * 4ull;
    }

    if (spec.q4s_sk) {
        // q4s_expert_scratch_bytes(T * KU, FF_R): 256-byte aligned gu + act buffers
        const uint64_t gu_b = ((T * KU * 2ull * FF_R * 4ull) + 255ull) & ~255ull;
        const uint64_t act_b = ((T * KU * FF_R * 4ull) + 255ull) & ~255ull;
        total_b += gu_b + act_b;
    }

    return total_b;
}

/// Conservative per-rank VRAM estimate (MiB) for Tp2PrefillQ4::init(chunk):
/// conservative summed device allocations rounded up to MiB plus 32 MiB CUDA allocator rounding margin.
inline int64_t tp2_prefill_est_mib(const ModelGeometry& g_local, int64_t chunk,
                                   const Tp2PrefillBudgetSpec& spec) noexcept {
    if (chunk <= 0) return 0;
    const uint64_t b = tp2_prefill_workspace_bytes(g_local, chunk, spec);
    return (int64_t) ((b + (1ull << 20) - 1ull) >> 20) + int64_t{32};
}

/// CUDA 2 MiB slab rounding + device residency-table overhead of ExpertCache::open on each TP=2 rank,
/// kept out of xcache / xcache1 so post-cache free VRAM satisfies the zero-slack fit check.
constexpr int64_t kTp2CacheAlignMib = 8;

/// Extra headroom (above vram_reserve_mib) rank 1 keeps out of xcache1 so at least a
/// minimal TP=2 prefill chunk plus rank 1 verifier/graphs fit even at 1M context.
inline int64_t tp2_rank1_keep_extra_mib(const ModelGeometry& g_local, int64_t requested_chunk,
                                        bool serve, const Tp2PrefillBudgetSpec& spec,
                                        int64_t late1_mib) noexcept {
    const int64_t cap = tp2_prefill_cap_chunk(requested_chunk, serve);
    const int64_t min_chunk = cap > 0 ? (cap < 512 ? cap : int64_t{512}) : int64_t{0};
    const int64_t need = (min_chunk > 0 ? tp2_prefill_est_mib(g_local, min_chunk, spec) + kTp2CacheAlignMib : int64_t{0}) +
                         (late1_mib > 0 ? late1_mib : int64_t{0});
    return need > 512 ? need : int64_t{512};
}

/// Predict rank 1's free VRAM (MiB) after its disjoint EP-2 expert cache allocates,
/// matching the rank-1 fill rule (`keep1 = reserve_mib + keep1_extra_mib`, taking at most `exp1_bytes`).
inline int64_t tp2_pred_rank1_free_mib(uint64_t free1_bytes, uint64_t exp1_bytes, int reserve_mib,
                                       int64_t keep1_extra_mib = 512) noexcept {
    const uint64_t extra = keep1_extra_mib > 0 ? (uint64_t) keep1_extra_mib : 0ull;
    const uint64_t keep1 = ((uint64_t) (reserve_mib > 0 ? reserve_mib : 0) + extra) << 20;
    const uint64_t room1 = free1_bytes > keep1 ? (free1_bytes - keep1) : 0ull;
    const uint64_t take1 = exp1_bytes < room1 ? exp1_bytes : room1;
    return free1_bytes > take1 ? (int64_t) ((free1_bytes - take1) >> 20) : int64_t{0};
}

/// Pick the largest TP=2 serve prefill chunk in {cap_chunk, 4096, 2048, 1024, 512, 256, 128, 64}
/// (at most cap_chunk) whose per-rank workspace fits within both ranks' available VRAM alongside
/// each rank's post-prefill headroom (`keep0_mib` on GPU0, `keep1_mib` on GPU1) with zero slack.
/// Pass `free0_mib < 0` or `free1_mib < 0` to leave that rank unconstrained during pre-cache planning.
/// Every candidate (including small chunks) is checked; returns 0 if none fits.
inline int64_t tp2_prefill_fit_chunk(const ModelGeometry& g_local, int64_t cap_chunk,
                                     const Tp2PrefillBudgetSpec& spec,
                                     int64_t free0_mib, int64_t keep0_mib,
                                     int64_t free1_mib, int64_t keep1_mib) noexcept {
    if (cap_chunk <= 0) return 0;
    const int64_t cands[8] = {cap_chunk, 4096, 2048, 1024, 512, 256, 128, 64};
    for (int64_t cand : cands) {
        if (cand <= 0 || cand > cap_chunk) continue;
        const int64_t est = tp2_prefill_est_mib(g_local, cand, spec);
        const bool ok0 = (free0_mib < 0) || (free0_mib >= est + keep0_mib);
        const bool ok1 = (free1_mib < 0) || (free1_mib >= est + keep1_mib);
        if (ok0 && ok1) return cand;
    }
    return 0;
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
