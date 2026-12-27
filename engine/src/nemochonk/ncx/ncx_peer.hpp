// ncx_peer.hpp - two-GPU routed experts for ncx (nc-peer lane).
//
// Expert parallelism over the 768-dim latent, EP-2: GPU 0 runs the trunk (attention, dense, shared experts, lm_head, KV) and
// owns a share of the routed experts; GPU 1 owns the rest of them and holds nothing else. Per MoE layer the primary sends the
// router ids and the latent [T,768] bf16 (1.5 KiB per row) to GPU 1, both cards compute only the pairs of the experts they own,
// GPU 1 sends its pair rows back and the primary combines in the original k order (so the result is bit-identical to one GPU).
// The routed branch reads the PRE-mixer residual (shortcut MoE), so GPU 1's work overlaps the mixer and the shared expert of the
// same layer on GPU 0.
//
// Transport: direct peer copies (cudaMemcpyPeerAsync) where cudaDeviceCanAccessPeer says yes, otherwise explicit staging through
// pinned host memory on dedicated copy streams. Both are event-ordered, nothing blocks the host.
//
// Placement (plan_owner): per layer, the experts sorted by STRP prior heat are placed greedily on the card whose weighted load is
// lowest (the same objective as the pack's EpDisjointPlanner: heat balance first, bytes second) under per-card byte quotas, so an
// asymmetric pair (different VRAM) gets the share it can hold.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

namespace ncx {

struct PeerPlan {
    std::vector<uint8_t> owner;  // [n_moe * n_experts] -> 0 primary, 1 peer
    uint64_t bytes[2] = {0, 0};
    double heat[2] = {0, 0};     // summed prior heat of each card (mean over layers of the per-layer share)
    double share0 = 0;           // achieved heat share of the primary, mean over layers
    double worst_layer_share0_err = 0;
    int n_moe = 0, n_exp = 0;
    bool out_of_room = false;    // set when the plan failed because the two cards lack room (not a malformed pack or share)
};

// cap_bytes: expert bytes each card can hold. target_share0: heat share the primary should serve (0 < s < 1).
bool peer_plan_owner(const Pack& pack, const uint64_t cap_bytes[2], double target_share0, PeerPlan& out, std::string& err);

// Fill only the peer by descending prior. The primary keeps its dynamic pool.
bool peer_plan_pool(const Pack& pack, uint64_t cap1, PeerPlan& out, std::string& err);

class PeerExperts {
public:
    ~PeerExperts();
    // dev0/dev1: CUDA device ids; st0: the engine's stream on dev0; xs0: the engine's expert scratch on dev0.
    // Allocates the peer-side scratch only; shards are uploaded by load_shards().
    bool init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err, bool pool = false, int super_tmax = 0);
    // free bytes on dev1 after init() (what the peer shard may use)
    size_t peer_free_bytes() const;
    bool load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err);
    bool load_peer_only(const Pack& pack, const PeerPlan& plan, std::string& err);
    bool p2p() const { return p2p_; }
    int dev0() const { return dev0_; }
    int dev1() const { return dev1_; }
    uint64_t shard_bytes(int r) const { return shard_bytes_[r]; }
    double peer_wait_ms() const { return 0; }

    // ---- per MoE layer (all calls are asynchronous) ----
    // 1) on st0 after router + down projection: send ids and latent to the peer and start its expert kernels.
    // dispatch_begin/dispatch_end split the peer launch from the return copy so GPU1 can run staged
    // GPU0-owned expert groups between them during prefill (dispatch() keeps the old behavior).
    void dispatch(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                  const __half* d_zh0 = nullptr, const __half* d_zhraw0 = nullptr);
    void dispatch_begin(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                        const __half* d_zh0 = nullptr, const __half* d_zhraw0 = nullptr);
    // Split form for staged prefill: prepare copies inputs and latent; launch_peer enqueues the
    // peer-owned expert kernel. Staged expert kernels may be enqueued between the two calls.
    void dispatch_prepare(int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                          const __half* d_zh0 = nullptr, const __half* d_zhraw0 = nullptr);
    void dispatch_launch_peer(int moe_slot, int T, float clamp);
    void dispatch_end();

    // ---- prefill staging on GPU1 (optional, peer P2P only) ----
    bool alloc_prefill_stage(const std::vector<size_t>& group_bytes, std::string& err);
    int prefill_stage_buffers() const { return stg_nbuf_; }
    uint8_t* prefill_stage_buf(int b) const { return d_stgbuf1_ ? d_stgbuf1_ + (size_t)b * stg_group_bytes_ : nullptr; }
    uint8_t* prefill_stage_group_buf(int gi) const { return (d_stgbuf1_ && gi >= 0 && gi < (int)stg_off_.size()) ? d_stgbuf1_ + stg_off_[(size_t)gi] : nullptr; }
    int prefill_stage_dep(int gi) const { return (gi >= 0 && gi < (int)stg_dep_.size()) ? stg_dep_[(size_t)gi] : -1; }
    bool upload_prefill_stage_table(const std::vector<ExpDesc>& table, const std::vector<uint8_t>& stage_mask, std::string& err);
    bool upload_prefill_layer_table(const std::vector<ExpDesc>& table, const std::vector<int>& group_slot, std::string& err);
    void prefill_stage_copy(int gi, int count, const uint8_t* const* srcs, const uint32_t* bytes);
    void prefill_stage_skip(int gi);
    // Packed single-DMA form: hostbuf already contains the group's experts at the same 256-byte aligned offsets
    // described by the staging table. hb selects which of the two host pack buffers this copy reads from.
    void prefill_stage_copy_packed(int gi, const void* hostbuf, uint32_t bytes, int hb);
    void stage_pack_sync(int hb);
    void prefill_stage_compute(int gi, int T, float clamp);
    void prefill_stage_compute_layer(int moe_slot, int g0, int gn, int T, float clamp);
    void prefill_stage_gpu0_ready(cudaStream_t st0);
    void prefill_partial_gpu0(int T, const int32_t* d_ids0, const float* d_wts0, float* y0, cudaStream_t st0);
    void prefill_stage_y0copy(int T, const float* y0);
    float* gpu0_y() const { return d_yp0_; }
    // GPU1 pair-row buffer (peer-owned + staged + direct-stored GPU0 rows when enabled).
    float* prefill_y1() const { return xs1_.y; }
    void finish_staged(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0,
                       __nv_bfloat16* d_z_out, cudaStream_t st0);
    void disable_prefill_stage();
    // 2) on st0: this card's own pairs (the engine passes its scratch / e8p table)
    void run_local(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                   ExpertScratch& xs0, cudaStream_t st0);
    // 3) on st0 when the routed output is needed: wait for the peer rows and combine (bit-identical order to the single GPU path)
    void finish(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                cudaStream_t st0);

    // ---- direct mode (decode, T <= 8): no events, no host calls per layer. The two cards hand over through a mailbox in pinned
    // host memory and poll its flags from inside kernels, so the whole decode step is CUDA-graph capturable on both cards
    // (the PR engine's STRATA_PEER_DIRECT_SIGNAL idea). begin_token() launches the peer card's graph for the whole token and must
    // be called once at the start of every forward() before the first dispatch(); it does nothing when use_direct(T) is false.
    bool use_direct(int T) const { return direct_ && T <= kDirectMaxT; }
    void begin_token(int T, float clamp);
    static constexpr int kDirectMaxT = 8;

private:
    bool upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err);
    bool direct_ = true, timing_ = false;
    cudaEvent_t tev_[2][64] = {}, tev1_[2][64] = {};
    void* mb_ = nullptr;          // Mailbox in pinned host memory
    uint32_t* d_c0_ = nullptr;    // per-card call counters
    uint32_t* d_c1_ = nullptr;
    void* gexec1_[kDirectMaxT + 1] = {};  // cudaGraphExec_t of the peer card's token, per T
    int dev0_ = 0, dev1_ = 1, tmax_ = 0, cap_tmax_ = 0, n_exp_ = 512, n_moe_ = 0;
    bool p2p_ = false;
    uint64_t shard_bytes_[2] = {0, 0};
    // peer (dev1) side
    cudaStream_t s1_ = nullptr;
    uint8_t* d_sec1_ = nullptr;
    ExpDesc* d_tab1_ = nullptr;
    std::vector<ExpDesc> tab1_host_; // host mirror of resident peer descriptor table
    uint8_t* d_e8p1_ = nullptr;
    int32_t* d_ids1_ = nullptr;
    __nv_bfloat16* d_lat1_ = nullptr;
    __half* d_raw1_ = nullptr;
    ExpertScratch xs1_;
    // primary (dev0) side
    uint8_t* d_sec0_ = nullptr;
    ExpDesc* d_tab0_ = nullptr;
    uint8_t* d_own1_ = nullptr;  // [n_moe * n_exp] 1 = peer owns it
    float* d_yp0_ = nullptr;     // peer rows landing buffer [T*10, 768]
    float* d_y0copy1_ = nullptr; // dev1 local DMA copy of dev0 pair-row buffer [T*10, 768]
    cudaEvent_t ev_y0copy_ = nullptr;
    cudaStream_t s0c_ = nullptr; // dev0 copy stream (staged return path)
    // prefill staging on dev1 (cold GPU0-owned experts staged over H2D and computed by the peer card)
    std::vector<uint8_t> own1_host_;
    int total_experts_ = 0;
    uint8_t* d_stgbuf1_ = nullptr;
    size_t stg_group_bytes_ = 0;
    int stg_nbuf_ = 0, stg_ngroups_ = 0;
    std::vector<size_t> stg_bytes_, stg_off_;
    std::vector<int> stg_dep_;
    std::vector<uint8_t> stg_g0_skip_;   // groups computed on GPU0 from mapped host (no H2D copy / GPU1 compute)
    ExpDesc* d_stgtab1_ = nullptr;
    ExpDesc* d_layertab1_ = nullptr; // per-layer fused descriptor table for staged compute
    cudaStream_t s1c_ = nullptr;
    cudaStream_t s1c2_ = nullptr;
    cudaStream_t s1o_ = nullptr;        // peer-owned experts stream (runs concurrently with staged compute)
    cudaEvent_t ev_prep_ = nullptr, ev_own_ = nullptr;
    ExpertScratch xs1_stg_;             // staged-group scratch views (second half of xs1_.h)
    std::vector<cudaEvent_t> stg_ev_copy_, stg_ev_copy2_, stg_ev_done_;
    uint8_t* d_rowmask0_ = nullptr;
    uint8_t* d_rowmask1_ = nullptr;
    size_t rowmask1_cap_ = 0, layertab1_cap_ = 0, stgtab1_cap_ = 0;
    float* d_wts1_ = nullptr;
    cudaEvent_t ev_g0_ = nullptr;
    cudaEvent_t stg_ev_host_[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t rowmask_bytes_ = 0;
    bool stg_active_ = false;
    size_t pending_ny_ = 0;
    // staging (no P2P)
    uint8_t* h_disp_ = nullptr;  // [T*10 ids | T*768 bf16]
    float* h_ret_ = nullptr;     // [T*10, 768]
    cudaEvent_t ev_in_ = nullptr, ev_out_ = nullptr, ev_yp_ = nullptr, ev_merge_ = nullptr;
    bool merge_recorded_ = false;
    bool inited_ = false;
    size_t sz_ids_ = 0, sz_lat_ = 0, sz_y_ = 0;
};

}  // namespace ncx
