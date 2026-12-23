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
    MtpProxyResult* h_proxy_out = nullptr;  // pinned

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

    // GDP rollback buffers (HIST_SLOTS per GDP layer)
    std::vector<float*> gdp_S_hist, gdp_prev_hist;
    GdpRollbackDesc* d_rb = nullptr;
    int n_rb = 0;
    uint32_t rb_max = 0;

    // Captured SYCL command graphs (opaque holders to avoid heavy header bloat)
    struct Graphs;
    std::unique_ptr<Graphs> graphs;

    // Cleanroom 3-gram history LOOK drafter + adaptive cost gate
    std::vector<int32_t> look_toks;
    std::vector<int32_t> look_htab;
    double ewma_ver[HIST_SLOTS + 1]{};
    double ewma_draft = 0.0012;
    double ewma_acc = 0.50;

    // Stats (total + per-source LOOK vs DMTP-5)
    uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
    uint64_t look_cycles = 0, look_drafted = 0, look_accepted = 0;
    uint64_t mtp_cycles = 0, mtp_drafted = 0, mtp_accepted = 0;
    double t_draft = 0.0, t_verify = 0.0, t_post = 0.0;
    void reset_stats() {
        cycles = drafted = accepted = emitted = 0;
        look_cycles = look_drafted = look_accepted = 0;
        mtp_cycles = mtp_drafted = mtp_accepted = 0;
        t_draft = t_verify = t_post = 0.0;
    }

    MtpState();
    ~MtpState();
};

bool mtp_load(Engine& E, const std::string& dmtp5_path);
void mtp_begin_request(Engine& E, const int32_t* prompt, int n);
void mtp_note_tokens(Engine& E, const int32_t* toks, int n);
void mtp_flush_ctx(Engine& E);
void mtp_forward_batch(Engine& E, const int32_t* tok, const float* hidden, int N, bool commit);
void mtp_prefill_tail(Engine& E, const int32_t* prompt, int Pn, const float* h_chunk, int chunk_off, int chunk_T, bool& have_prev);
MtpProxyResult mtp_draft_step(Engine& E, int32_t tok, int cell_pos, int step_kind);
int mtp_spec_cycle(Engine& E, int32_t y_cur, int budget, std::vector<int32_t>& emitted, bool& stop);

}  // namespace ncsy
