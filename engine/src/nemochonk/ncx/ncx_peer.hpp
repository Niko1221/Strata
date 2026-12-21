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

#include <atomic>
#include <deque>
#include <mutex>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

namespace ncx {

struct PeerPlan {
    std::vector<uint8_t> owner;  // [n_moe * n_experts] -> 0 primary, 1 peer, 2 host RAM (computed by the CPU)
    uint64_t bytes[2] = {0, 0};
    uint64_t cpu_bytes = 0;      // bytes of the experts left in host RAM (the coldest ones, when the two cards cannot hold all)
    size_t n_cpu = 0;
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
    bool init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err, bool pool = false);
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
    // d_wts0 (optional): the routing weights; with them a prefill chunk of the hybrid plan sends back the peer's partial sums
    // [T, 768] instead of all its pair rows [T*10, 768] (NCX_HYBRID_PEER_PSUM, see ncx_peer.cu)
    void dispatch(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                  const float* d_wts0 = nullptr);
    // 2) on st0: this card's own pairs (the engine passes its scratch / e8p table)
    void run_local(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                   ExpertScratch& xs0, cudaStream_t st0);
    // 2b) hybrid plan only: pairs of the experts left in host RAM are computed by the CPU and written into this card's rows
    bool has_cpu() const { return has_cpu_; }
    void run_cpu(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, ExpertScratch& xs0, cudaStream_t st0,
                 float clamp = 0.f, const uint8_t* d_e8p0 = nullptr);
    // 2c) DualGPU fast hybrid prefill (NCX_HYBRID_FAST_PREFILL, default on): a prefill chunk asks for its router ids right after
    // dispatch() (stage_request, no host wait) and copies + computes the RAM experts it routes to after the engine has queued the
    // mixer and the shared expert (stage_finish): the host waits on an event while the GPU computes, the slabs come from a pinned
    // copy of the RAM experts on a copy stream. Replaces run_cpu() for such a chunk; decode steps never take it.
    bool fast_prefill(int T) const { return fp_on_ && has_cpu_ && h_ram_ && d_stage_ && !use_direct(T) && T >= stage_min_t_; }
    void stage_request(int moe_slot, int T, const int32_t* d_ids0, cudaStream_t st0);
    void stage_finish(int moe_slot, int T, const int32_t* d_ids0, ExpertScratch& xs0, cudaStream_t st0, float clamp, const uint8_t* d_e8p0);
    // 3) on st0 when the routed output is needed: wait for the peer rows and combine (bit-identical order to the single GPU path)
    void finish(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                cudaStream_t st0);

    // Layer-major peer-pool prefill keeps partial sums in FP32 across expert groups.
    void combine_accum(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, float* d_z_acc,
                       bool first_group, cudaStream_t st0);

    // ---- direct mode (decode, T <= 8): no events, no host calls per layer. The two cards hand over through a mailbox in pinned
    // host memory and poll its flags from inside kernels, so the whole decode step is CUDA-graph capturable on both cards
    // (the PR engine's STRATA_PEER_DIRECT_SIGNAL idea). begin_token() launches the peer card's graph for the whole token and must
    // be called once at the start of every forward() before the first dispatch(); it does nothing when use_direct(T) is false.
    bool use_direct(int T) const { return direct_ && T <= kDirectMaxT; }
    void begin_token(int T, float clamp, cudaStream_t st0 = nullptr, int upto = 0);
    static constexpr int kDirectMaxT = 8;

private:
    bool upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err);
    bool direct_ = true, timing_ = false;
    cudaEvent_t tev_[2][64] = {}, tev1_[2][64] = {};
    void* mb_ = nullptr;          // Mailbox in pinned host memory
    uint32_t* d_c0_ = nullptr;    // per-card call counters
    uint32_t* d_c1_ = nullptr;
    void* gexec1_[kDirectMaxT + 1] = {};  // cudaGraphExec_t of the peer card's token, per T
    int dev0_ = 0, dev1_ = 1, tmax_ = 0, n_exp_ = 512, n_moe_ = 0;
    bool p2p_ = false;
    uint64_t shard_bytes_[2] = {0, 0};
    // peer (dev1) side
    cudaStream_t s1_ = nullptr;
    uint8_t* d_sec1_ = nullptr;
    ExpDesc* d_tab1_ = nullptr;
    uint8_t* d_e8p1_ = nullptr;
    int32_t* d_ids1_ = nullptr;
    __nv_bfloat16* d_lat1_ = nullptr;
    ExpertScratch xs1_;
    // primary (dev0) side
    uint8_t* d_sec0_ = nullptr;
    ExpDesc* d_tab0_ = nullptr;
    uint8_t* d_own1_ = nullptr;  // [n_moe * n_exp] 1 = peer owns it
    float* d_yp0_ = nullptr;     // peer rows landing buffer [T*10, 768]
    cudaStream_t s0c_ = nullptr; // dev0 copy stream (staged return path)
    // staging (no P2P)
    uint8_t* h_disp_ = nullptr;  // [T*10 ids | T*768 bf16]
    float* h_ret_ = nullptr;     // [T*10, 768]
    cudaEvent_t ev_in_ = nullptr, ev_out_ = nullptr, ev_yp_ = nullptr, ev_merge_ = nullptr;
    bool merge_recorded_ = false;
    bool inited_ = false;
    size_t sz_ids_ = 0, sz_lat_ = 0, sz_y_ = 0;
    // hybrid plan: experts in host RAM
    bool has_cpu_ = false;
    const Pack* pack_ = nullptr;
    std::vector<uint8_t> h_owner_;
    void* cpool_ = nullptr;       // NcxCpuExpertPool
    int32_t* h_ids_ = nullptr;    // pinned [T*10]
    uint16_t* h_lat_ = nullptr;   // pinned [T*768] bf16
    float* h_ycpu_ = nullptr;     // pinned [T*10, 768]
    int32_t* h_cpidx_ = nullptr;  // pinned [T*10]
    float* d_ycpu_ = nullptr;
    int32_t* d_cpidx_ = nullptr;
    std::vector<float> h_zf_;
    uint64_t cpu_calls_ = 0, cpu_steps_ = 0;
    uint8_t* d_own2_ = nullptr;   // [n_moe * n_exp] 0 primary, 1 peer, 2 host RAM (direct-mode combine)
    std::thread cpu_thread_;
    std::atomic<bool> cpu_stop_{false};
    void cpu_loop();
    std::vector<uint32_t> h_use_;  // [n_moe * n_exp] picks seen in direct mode
    // prefill of the hybrid plan: the RAM experts a chunk uses are copied to this card in rounds and computed there
    uint8_t* d_stage_ = nullptr;   // device staging, stage_cap_ bytes
    uint8_t* h_stage_ = nullptr;   // pinned host staging, same size
    size_t stage_cap_ = 0;
    ExpDesc* d_tabh_ = nullptr;    // [n_exp] descriptors of the staged experts of one layer (nullptr = not staged)
    std::vector<ExpDesc> h_tabh_;
    int stage_min_t_ = 16;         // chunks of at least this many rows use the staging path
    bool run_staged(int slot, int T, const int32_t* d_ids0, ExpertScratch& xs0, cudaStream_t st0, float clamp, const uint8_t* d_e8p0);
    // fast hybrid prefill (see stage_request / stage_finish)
    bool fp_on_ = false;               // NCX_HYBRID_FAST_PREFILL (default 1)
    const uint8_t* ram_src(size_t g) const;  // host-RAM expert g: pinned copy if any, else the file view
    uint8_t* h_ram_ = nullptr;         // pinned copy of the host-RAM experts (NCX_HYBRID_PIN_RAM, default 1)
    size_t h_ram_bytes_ = 0;
    std::vector<int64_t> h_ram_off_;   // expert -> offset in h_ram_, -1 none
    cudaStream_t s0s_ = nullptr;       // dev0 copy stream of the prefill staging
    cudaEvent_t ev_sids_ = nullptr, ev_scp_ = nullptr, ev_sfree_ = nullptr;
    bool sfree_rec_ = false, stage_pending_ = false;
    int stage_slot_ = -1, stage_T_ = 0;
    static constexpr int kTabRing = 16;
    ExpDesc* h_tabr_ = nullptr;        // pinned ring of staged tables [kTabRing][n_exp]
    int tabr_i_ = 0;
    std::vector<char> fp_want_;
    std::vector<int> fp_list_;
    uint64_t fp_chunks_ = 0, fp_staged_ = 0, fp_bytes_ = 0, fp_pc_ = 0;
    bool pc_async_dirty_ = false;      // table updates of the promotion cache were queued without a host sync (fast prefill)
    // peer partial sums for prefill chunks (NCX_HYBRID_PEER_PSUM, default 1)
    bool psum_on_ = false, psum_now_ = false;
    float* d_wts1_ = nullptr;          // dev1 [tmax*10] routing weights
    float* d_z1_ = nullptr;            // dev1 [tmax, 768] partial sums of the peer's pairs
    uint8_t* d_own1p_ = nullptr;       // dev1 [n_moe * n_exp] 1 = the peer owns it
    void fp_init(const Pack& pack, const PeerPlan& plan);
    void save_use();
    // DualGPU, hybrid plan: promotion cache. A RAM expert in use is copied to a slot on this card (the CPU answers its first use in a decode
    // step; a prefill chunk copies the ones it routes to), the least recently used slot gives way. Slots: a small dedicated block
    // (NCX_PEER_PROMOTE_MIB, default 128; 0 = cache off) and the tails of the KV buffers the context has not reached yet
    // (pc_add_region; NCX_PEER_PROMOTE_KV=0 turns those off): a slot is given back before the context grows into it.
    uint8_t* d_pc_ = nullptr;        // dedicated block on dev0
    uint8_t* h_pcs_ = nullptr;       // pinned staging of the decode path, kPcStage slabs
    uint8_t* h_pcsmall_ = nullptr;   // pinned: descriptors + owner bytes of the pending table updates
    size_t pc_slot_bytes_ = 0;
    int pc_slots_ = 0;
    bool pc_on_ = false;
    static constexpr int kPcStage = 8;
    static constexpr int kPcDesc = 8192;
    std::atomic<int> pc_stage_state_[kPcStage];  // 0 free, 1 filling, 2 ready, 3 uploading (freed at the next apply)
    cudaEvent_t pc_stage_ev_[kPcStage] = {};
    bool pc_direct_pending_ = false;
    int32_t pc_stage_g_[kPcStage] = {};
    struct PcRegion { uint8_t* base; size_t bytes, row_bytes; };
    std::vector<PcRegion> pc_regions_;
    std::vector<uint8_t*> pc_base_;    // slot -> device address
    std::vector<int32_t> pc_minrow_;   // slot -> first context row it overlaps (INT32_MAX: dedicated)
    std::vector<int32_t> pc_slot_g_;   // slot -> expert (-1 free)
    std::vector<int32_t> pc_g_slot_;   // expert -> slot, -1 none, -2 requested
    std::vector<uint32_t> pc_last_;    // slot -> tick of its last use
    // DualGPU: LFU admission + eviction (NCX_PEER_PROMOTE_LFU=0: plain LRU). Uses per expert, halved every pc_half_ ticks; a decode miss is
    // requested after pc_admit_ uses, and takes a slot from a resident expert only when it has pc_margin_ more uses than that one.
    std::vector<uint16_t> pc_freq_;
    bool pc_lfu_ = true;
    int pc_admit_ = 2, pc_margin_ = 2, pc_half_ = 2048;
    uint64_t pc_skipped_ = 0;
    void pc_count(size_t gi, int add) { if (pc_lfu_) { const uint32_t v = (uint32_t)pc_freq_[gi] + (uint32_t)add; pc_freq_[gi] = (uint16_t)(v > 65535u ? 65535u : v); } }
    std::atomic<uint32_t> pc_tick_{0};
    int32_t pc_frontier_ = 0;          // rows of context the running forward writes up to
    int pc_nd_ = 0;
    std::mutex pc_mu_;
    std::deque<int32_t> pc_req_;
    std::thread pc_thread_;
    uint64_t pc_promoted_ = 0, pc_dropped_ = 0, pc_evicted_ = 0, pc_bulk_ = 0;
    int pc_min_age_ = 32, pc_per_token_ = 2, pc_guard_rows_ = 1024;
    void pc_init(const Pack& pack, const PeerPlan& plan);
    void pc_loop();
    void pc_apply(cudaStream_t st0, int upto, int T = 1);
    int pc_pick_slot(uint32_t tick, int32_t g = -1);
    void pc_install(int slot, int32_t g, const uint8_t* h_src, cudaStream_t st0);
    void pc_demote(int slot, cudaStream_t st0);
public:
    size_t pc_reserve_ = 0;  // bytes of this card other parts allocate after the experts (draft layer, vision, engine reserve)
    void pc_set_reserve(size_t b) { pc_reserve_ = b; }
    void pc_add_region(void* base, size_t bytes, size_t row_bytes) { pc_regions_.push_back({(uint8_t*)base, bytes, row_bytes}); }
    int pc_used() const { int n = 0; for (int32_t g : pc_slot_g_) n += g >= 0; return n; }
};

}  // namespace ncx
