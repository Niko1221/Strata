#pragma once
// =============================================================================
// ncsy_mtp.hpp - Cleanroom Fast Partial-MTP (DMTP-5) speculative drafter for ncsy.
//   - Hot-64 MXFP4 experts + resident-masked top-6 router (~204 MiB)
//   - 8K symmetric-INT8 dense 16:1 NoPE MQA KV ring (~4.1 MiB, indexer-free)
//   - 15.5 MiB 2-bit unshrunk least-squares proxy draft head (16,384 Base + 512 Dynamic Context)
//     packed directly from target output.weight (supports both C_S8R and C_S4R!) + exact top-64 rescore
//   - Split W_e / W_h (u0 = W_e(norm_e(emb)) + W_h(norm_h(h))) + SYCL command_graph capture
//   - Chained depth 1-3 + lossless batched verify (T = 2..4) with 1-launch GDP rollback
// =============================================================================
#include "ncsy_mtp_kernels.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ncsy {

class Engine;

struct MtpLinear {
    uint8_t* dev = nullptr;
    int code = C_S8R;
    int rows = 0, cols = 0;
    bool fwht = false;
};

struct MtpState {
    static constexpr int PROXY_BASE = 16384;
    static constexpr int PROXY_CTX = 512;
    static constexpr int PROXY_PROMPT = 384;
    static constexpr int PROXY_ROWS = PROXY_BASE + PROXY_CTX;  // 16896
    static constexpr int PROXY_TILES = PROXY_ROWS / 32;        // 528
    static constexpr int HIST_SLOTS = 8;  // supports verify T <= 8 (LOOK up to 7, DMTP-5 chained depth 1..4)
    static constexpr uint32_t LOOK_MASK = 65535u;  // 64K-entry cleanroom 3-gram history table

    bool loaded = false;
    bool graph_on = true;
    bool look_on = true;
    bool ordered_costs = false;  // verification mode that owns the window timings
    int hot_experts = 64;
    int topk = 6;
    int W_mtp = 8192;
    int max_depth = 3;
    float dcut = 0.45f;
    float dcut_hi = 0.70f;  // only extend to depth 4 when explicitly requested via NCSY_MTP_DEPTH=4!
    int scratch_rows = 128;

    // Ring state
    int mpos = 0;
    int mpos_lo = 0;
    void reset_ring(int p = 0) { mpos = p; mpos_lo = p; }

    // Norms & router bias (F32 device pointers)
    float *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
    float *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr;
    float *router_bias = nullptr;

    // Linear projections (C_S8R / C_BF16)
    MtpLinear lin_e, lin_h;
    MtpLinear wq, wk, wv, wo;
    MtpLinear gate, down, up;
    MtpLinear sh_w1, sh_w2;

    // Hot-64 MXFP4 routed experts
    bool bmg_mx4 = false;
    uint8_t* d_sec4 = nullptr;
    uint8_t* d_res_mask = nullptr;
    ExpDev* d_exp = nullptr;

    // 8K INT8 NoPE MQA KV ring
    int8_t *kc_i8 = nullptr, *vc_i8 = nullptr;
    float *ks_f32 = nullptr, *vs_f32 = nullptr;
    MtpRingMeta* d_ring_meta = nullptr;
    MtpRingMeta* h_ring_meta = nullptr;  // pinned
    float *split_o = nullptr, *split_ml = nullptr;

    // 15.5 MiB 2-bit unshrunk proxy draft head + 512 dynamic context arena
    std::vector<int32_t> ids32k;
    std::vector<uint8_t> in_sub;   // [V]: 0=out, 1=base, 2=ctx
    std::vector<int32_t> ctx_ids;  // [512]
    int ctx_prompt_used = 0;
    int ctx_reply_cursor = 0;
    std::vector<int32_t> pend_rows, pend_toks;
    int32_t* d_dvocab = nullptr;
    sycl::vec<uint32_t, 4>* d_proxy_codes = nullptr;
    sycl::vec<sycl::half, 2>* d_proxy_scales = nullptr;
    float* d_proxy_xrot = nullptr;
    MtpActBlk32* d_proxy_act = nullptr;
    float *d_proxy_tm = nullptr, *d_proxy_tz = nullptr, *d_proxy_cval = nullptr;
    int32_t* d_proxy_crow = nullptr;
    int32_t *d_ctx_rows = nullptr, *d_ctx_toks = nullptr;
    int32_t *h_ctx_rows = nullptr, *h_ctx_toks = nullptr;  // pinned
    MtpProxyResult* d_proxy_out = nullptr;
    MtpProxyResult* h_proxy_out = nullptr;  // pinned [4] for single or chained draft readback
    // GPU-readable draft embedding rows [PROXY_ROWS * emb_row_bytes] (~104 MiB BF16) enabling chained draft graphs!
    uint8_t* d_draft_emb = nullptr;
    uint8_t* d_ctx_emb = nullptr;
    uint8_t* h_ctx_emb = nullptr;           // pinned [PROXY_CTX * emb_row_bytes]

    // Activation scratch buffers (sized for scratch_rows=128 batched prefill & N=1 graph steps)
    int32_t* tok_d = nullptr;
    int32_t* tok_h = nullptr;  // pinned
    uint8_t* emb_raw_d = nullptr;
    uint8_t* emb_raw_h = nullptr;  // pinned [scratch_rows * emb_row_bytes] for host-resident embeddings!
    float *emb = nullptr, *pe = nullptr, *ph = nullptr;
    float *u0_e = nullptr, *u0 = nullptr, *u1 = nullptr;
    float *out = nullptr, *out_b = nullptr, *h_prev = nullptr;
    float *x_attn = nullptr, *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *attn_o = nullptr, *mixer = nullptr;
    float *x_sc = nullptr, *x_ffn = nullptr, *glog = nullptr, *zin = nullptr, *eo = nullptr, *zn = nullptr;
    float *routed_out = nullptr, *sh_h = nullptr, *sh_out = nullptr;
    float *wts = nullptr, *h_exp = nullptr;
    int32_t* idx_d = nullptr;
    MultiItem* items_d = nullptr;

    // GDP rollback buffers (HIST_SLOTS per GDP layer; per-slot descriptor tables share the single history arena)
    bool rb_ready = false;
    std::vector<float*> gdp_S_hist, gdp_prev_hist;
    GdpRollbackDesc* d_rb = nullptr;
    std::vector<GdpRollbackDesc*> d_rb_slots;
    int n_rb = 0;
    uint32_t rb_max = 0;
    GdpRollbackDesc* rb_for_slot(int s) const {
        if (s >= 0 && static_cast<size_t>(s) < d_rb_slots.size() && d_rb_slots[static_cast<size_t>(s)]) {
            return d_rb_slots[static_cast<size_t>(s)];
        }
        return d_rb;
    }

    // Captured SYCL command graphs (opaque holders to avoid heavy header bloat)
    struct Graphs;
    std::unique_ptr<Graphs> graphs;

    // Cleanroom history LOOK drafter + adaptive cost-based draft-length & OFF controller (ported from MIT ncx_spec2.inc)
    std::vector<int32_t> look_toks;
    std::vector<int32_t> look_htab;
    struct CostBin { double acc = 0.0, dr = 0.0; };
    static constexpr int P_BINS = 8;
    double cw[HIST_SLOTS + 1]{};       // measured verify time (ms) for window size t = 1..8
    int cn[HIST_SLOTS + 1]{};          // count of steady-state measurements for t
    int seen[HIST_SLOTS + 1]{};        // cold warmup skips per t
    int64_t last_t[HIST_SLOTS + 1]{};  // last cost_tick when t was measured
    int64_t cost_tick = 0;
    int last_req_ctx = -1;
    int cal_plain_left = 0;            // initial plain steps to measure exact c1 at current context depth
    double mtp_draft_ms = 1.0;         // EWMA total draft time (ms)
    double mtp_step_ms = 0.35;         // EWMA per-chained-step draft time (ms)
    double rho0 = 0.25;                // prior marginal verify cost per extra row (fraction of c1)
    double margin = 0.02;              // required rate margin above plain for LOOK
    double mtp_gate = 0.96;            // pause MTP while measured rate ratio vs plain < mtp_gate (0 = never pause)
    double mtp_gate_sampled = 0.96;    // pause threshold for sampled (T > 0) requests
    int mtp_probe_every = 16;          // probe interval (cycles) while paused
    double mtp_rate_ratio = 1.06;      // EMA of (MTP cycle tok/ms) / (plain tok/ms)
    int since_mtp = 0;
    CostBin lb[4];                     // LOOK acceptance bins by match length
    CostBin mp[2][P_BINS];             // DMTP-5 greedy acceptance bins: [0=depth0, 1=chained][prob_bin 0..7]
    CostBin mp_s[2][P_BINS];           // DMTP-5 sampled acceptance bins
    int last_b[HIST_SLOTS]{};
    int last_mtp_len = 0;

    // Stats (total + per-source LOOK vs DMTP-5)
    uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0, plain_cycles = 0;
    uint64_t look_cycles = 0, look_drafted = 0, look_accepted = 0;
    uint64_t mtp_cycles = 0, mtp_drafted = 0, mtp_accepted = 0;
    double t_draft = 0.0, t_verify = 0.0, t_post = 0.0;
    void reset_stats() {
        cycles = drafted = accepted = emitted = plain_cycles = 0;
        look_cycles = look_drafted = look_accepted = 0;
        mtp_cycles = mtp_drafted = mtp_accepted = 0;
        t_draft = t_verify = t_post = 0.0;
    }

    MtpState();
    ~MtpState();
};

bool mtp_load(Engine& E, const std::string& dmtp5_path);
bool mtp_init_rollback(Engine& E);
void mtp_refresh_rollback_slots(Engine& E);
void mtp_begin_request(Engine& E, const int32_t* prompt, int n);
void mtp_note_tokens(Engine& E, const int32_t* toks, int n);
void mtp_flush_ctx(Engine& E);
void mtp_forward_batch(Engine& E, const int32_t* tok, const float* hidden, int N, bool commit);
void mtp_prefill_tail(Engine& E, const int32_t* prompt, int Pn, const float* h_chunk, int chunk_off, int chunk_T, bool& have_prev);
MtpProxyResult mtp_draft_step(Engine& E, int32_t tok, int cell_pos, int step_kind);
int mtp_spec_cycle(Engine& E, int32_t y_cur, int budget, std::vector<int32_t>& emitted, bool& stop,
                   const std::function<void(int)>& prep_sampler = nullptr,
                   const std::function<int(int)>& sample_row = nullptr,
                   Engine* peer0 = nullptr, float* h_stage = nullptr);

}  // namespace ncsy
