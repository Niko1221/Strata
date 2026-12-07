// src/ling32/ling32_engine.cu - see ling32_engine.hpp
#include "ling32_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>

namespace strata::ling32 {

namespace {
bool cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
struct Act {
    const void* p = nullptr;
    bool q8 = false;
};
struct CbCtx {
    DemandSink* sink;
    int il, k, n;
    const int* host;
};
// STRATA_L32_LA_TIME=1: what the lookahead costs the compute thread (printed at exit)
std::atomic<long long> g_la_cpu_ns{0}, g_la_sync_ns{0}, g_la_cb_ns{0}, g_la_calls{0}, g_la_cbs{0};
bool la_time_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_L32_LA_TIME");
        if (!e || e[0] != '1') return false;
        std::atexit([] {
            std::fprintf(stderr, "lookahead cost: %lld lookahead_at calls, %.3f s of compute-thread time in them (%.3f s waiting for a snapshot slot), %lld host callbacks %.3f s\n",
                         g_la_calls.load(), g_la_cpu_ns.load() * 1e-9, g_la_sync_ns.load() * 1e-9, g_la_cbs.load(), g_la_cb_ns.load() * 1e-9);
        });
        return true;
    }();
    return on;
}
// Where the tiers' lookahead predictor runs.  HIP (Windows iGPU, R9700): on the compute stream, because a second stream with its events cost 11 ms per decode token there.  CUDA: on the
// separate lookahead stream, which overlaps with the layer (the compute-stream form measured -6 % on an RTX 4090).  STRATA_L32_LA_INLINE=0/1 overrides.
bool la_inline() {
    static const bool v = [] {
        if (const char* e = std::getenv("STRATA_L32_LA_INLINE")) return e[0] == '1';
#if defined(STRATA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}
constexpr int kKvMargin = 512;   // lazy latent KV: rows kept free above the position (the attention kernels may read a tile past it)
bool mtp_grouped_on() {   // the MTP layer's 2 / 3-bit experts on the grouped tensor-core tiles in prefill chunks (the drafter only: the verify stays exact); STRATA_L32_MTP_GROUPED=0 restores the per-pair kernels
    static const bool v = [] { const char* e = std::getenv("STRATA_L32_MTP_GROUPED"); return !(e && e[0] == '0'); }();   // AMD too: the wmma2 expert tiles decode the 2 / 3-bit codes
    return v;
}
bool mtp_tc_check() {   // STRATA_L32_MTP_TC_CHECK=1: compare the MTP layer's grouped experts with the per-pair kernels (measurement only)
    static const bool v = std::getenv("STRATA_L32_MTP_TC_CHECK") != nullptr;
    return v;
}
int la_dbg() {   // STRATA_L32_LA_DBG (measurements only; predictions become garbage / absent): bit 0 no host callback, bit 1 no predictor kernels
    static const int v = [] { const char* e = std::getenv("STRATA_L32_LA_DBG"); return e ? std::atoi(e) : 0; }();
    return v;
}
void CUDART_CB la_callback(void* u) {
    const CbCtx* c = static_cast<const CbCtx*>(u);
    const auto t0 = std::chrono::steady_clock::now();
    if (c->sink) c->sink->on_prediction(c->il, c->k, c->host, c->n, kLookaheadTopN);
    if (la_time_on()) { g_la_cb_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(); ++g_la_cbs; }
}
}  // namespace

struct Ling32Engine::StageCtx {
    Ling32Engine& E;
    GpuModel& m;
    const Cfg& c;
    int device = 0, layer_first = 0, layer_last = 0;   // this stage's device and its layers [first, last)
    bool has_embed = true, has_head = true;            // the stage that embeds the ids / holds the final norm and lm_head
    cudaStream_t st = nullptr, la = nullptr, st2 = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr, ev_sh = nullptr;
    float* ysh = nullptr;   // shared expert output when it runs on st2
    int Nmax = 0, D = 0, C = 0, Kmax = 0;
    // activations
    float *x = nullptr, *h = nullptr, *cur = nullptr;
    float *proj = nullptr, *qn = nullptr, *kn = nullptr, *vc = nullptr, *ko = nullptr, *beta = nullptr;
    float *q = nullptr, *q_lat = nullptr, *q_lat_n = nullptr, *ckv = nullptr, *qabs = nullptr, *ctx = nullptr, *av = nullptr, *gate = nullptr;
    // Bailing Loop Adapter scratch (allocated only when c.is_looped())
    float *h_prelude = nullptr, *loop_states[2] = {nullptr, nullptr}, *loop_keys = nullptr;
    float *loop_msg_a = nullptr, *loop_msg_m = nullptr, *loop_cat = nullptr, *loop_z = nullptr;
    float *loop_gain = nullptr, *loop_forget = nullptr, *loop_gated = nullptr;
    float *g = nullptr, *u = nullptr, *a = nullptr;
    float *rlog = nullptr, *rw = nullptr, *gu = nullptr, *ye = nullptr, *logits = nullptr;
    int lrows = 0;                                // rows of `logits` (EngineOptions::logits_rows)
    int* ridx = nullptr;
    bool h_ready = false;           // the previous MoE layer's combine kernel already wrote this layer's input rmsnorm into h
    float* kscr = nullptr;          // chunk-parallel KDA: the state-independent per-chunk tiles (kda_chunk_scratch_floats(Nmax))
    size_t kscr_floats = 0;
    int* ecnt = nullptr;            // fused routed experts: queue / done / per-expert counters (self-resetting)
    unsigned int* rcnt = nullptr;   // fused router: blocks-done counter (self-resetting)
    int* ids = nullptr;
    void* actp = nullptr;                       // routed-expert hidden: Q8Blk or float
    gpu::Q8Blk* q8[2] = {nullptr, nullptr};     // activation slots
    float* fa[2] = {nullptr, nullptr};          // float-activation slots (FWHT output when not Q8)
    // state
    std::vector<float*> S, hist;                // per layer (null for MLA layers), views into the pools
    float *S_pool = nullptr, *hist_pool = nullptr, *S_ck = nullptr, *hist_ck = nullptr;
    size_t S_sz = 0, hist_sz = 0;
    int n_kda = 0;
    std::vector<void*> cache;                   // per layer fp16 [max_ctx, 576] (null for KDA layers)
    std::vector<int> kv_cap_l;                  // rows allocated per cache (lazy KV: E.opt.kv_init_ctx at the start, grown by grow_kv; max_ctx otherwise)
    int kv_cap = 0;                             // the smallest of them
    bool oom_injected = false;                  // STRATA_L32_LAZY_OOM test hook: the failure was injected
    std::vector<void*> cache2;                  // study (opt.age_recent > 0): the older, rounded copy of every latent cache (fp32)
    // lookahead
    static constexpr int kRing = 6;
    float* snap[kRing] = {};
    cudaEvent_t snap_ready[kRing] = {}, snap_done[kRing] = {};
    bool snap_used[kRing] = {};
    int ring_next = 0;
    float *la_u = nullptr, *la_logits = nullptr;
    gpu::Q8Blk* la_q8 = nullptr;
    float* la_f = nullptr;
    std::vector<int*> d_pred[2];                // [il] -> [Nmax * kLookaheadTopN]
    std::vector<int*> d_pred1, h_pred1;         // the k = 1 predictor (EngineOptions::lookahead_k1): the layer own router on the residual that enters the layer
    std::vector<int*> h_pred[2];
    std::vector<int*> hp_dev[2];                // device-visible alias of h_pred: the compute-stream predictor writes its ranked list there directly (no D2H copy)
    std::vector<char> pred_ok[2];
    std::vector<std::vector<int>> la_targets[2];  // [ki][s] -> target layers
    std::vector<std::unique_ptr<CbCtx>> cbs;
    struct PendingPred { int il, k, n; const int* host; };
    std::vector<PendingPred> pend;   // predictions enqueued on the compute stream, delivered to the store after the next router sync
    void flush_predictions() {
        for (const PendingPred& p : pend) E.sink_->on_prediction(p.il, p.k, p.host, p.n, kLookaheadTopN);
        pend.clear();
    }
    std::vector<int*> h_ridx;
    std::vector<float*> h_rw;
    gpu::MoeTcWork tcw;
    std::map<long long, cudaGraphExec_t> graphs;   // captured steps: key = N * 2^20 + n_logits (forward); 2^40 + Kt * 2^24 + N * 64 + K (speculative cycle).  64-bit: long is 32 bits on Windows
    std::set<long long> graph_seen;                // keys that ran once eagerly (static kernel attributes are set then)
    void* hx_ws = nullptr;      // AMD expanded-form MLA (mla_hipx): workspace, the fp16 x 256 copies of wk_b / wv_b per MLA layer
    size_t hx_ws_bytes = 0;
    std::vector<uint16_t*> hx_wk, hx_wv;
    void* mla_ws = nullptr;     // scratch of the split-K latent attention (mla_kernel > 0)
    size_t mla_ws_bytes = 0;
    void* mla_exp_ws = nullptr;   // workspace of the expanded-form MLA prefill (mla_expanded)
    size_t mla_exp_ws_bytes = 0;
    int* d_pos = nullptr;      // device copy of the position of the first token of the running call
    int* h_pos = nullptr;       // pinned source of that copy
    void set_pos(int pos) { *h_pos = pos; cudaMemcpyAsync(d_pos, h_pos, sizeof(int), cudaMemcpyHostToDevice, st); }
    // pictures (forward_mm): rope delta of the text after a prompt with pictures (device scalar, read by every MLA layer), per-call picture rows and M-RoPE positions
    int* d_rdelta = nullptr;
    float* mm_emb = nullptr;
    uint8_t* mm_flag = nullptr;
    int* d_mpos = nullptr;
    bool mm_embed_on = false, mm_mpos_on = false;       // set by forward_mm for the duration of one call
    bool mm_alloc(std::string& err) {
        if (mm_emb) return true;
        return cu(cudaMalloc(reinterpret_cast<void**>(&mm_emb), static_cast<size_t>(Nmax) * D * sizeof(float)), "cudaMalloc (picture rows)", err) &&
               cu(cudaMalloc(reinterpret_cast<void**>(&mm_flag), static_cast<size_t>(Nmax)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&d_mpos), static_cast<size_t>(Nmax) * 3 * sizeof(int)), "cudaMalloc", err);
    }
    void set_rdelta(int v) {
        int* hp = nullptr;
        cudaMallocHost(reinterpret_cast<void**>(&hp), sizeof(int));
        *hp = v;
        cudaMemcpyAsync(d_rdelta, hp, sizeof(int), cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        cudaFreeHost(hp);
    }
    bool la_enabled = false;
    // speculative decoding (MTP drafting): see Ling32Engine::spec_*
    SpecState spec;   // the cycle record, sampling config and q records of the speculative run
    SpecParams sp;
    int sB = 0;                                  // drafted slots per block
    float *snapS = nullptr, *snapH = nullptr;    // per-token KDA state snapshots [n_kda][snap_slots][S_sz]; conv history sequences [n_kda][3][C][ext_len]
    int snap_slots = 0, ext_len = 0;
    bool snap_active = false;                    // the running step is a verify batch: the KDA layers record snapshots
    float* tv = nullptr;
    int* ti = nullptr;                           // top-K of the verify rows [(sB + 1)][64]
    int Kt = 1;
    int* h_out = nullptr;                        // pinned copy of the result record (16 ints)
    int h_dnext = 0;
    bool upd_hook = false;                       // forward(): append the MTP cache rows of the chunk after the body (prefill)
    void enqueue_cycle(int N, int K);
    // ---- MTP drafting (the upstream MTP layer from the sidecar, applied once per verified row and K times chained for the next block)
    bool mtp_on = false;
    float *mE = nullptr, *mcat = nullptr, *mout = nullptr, *mrow = nullptr, *mlog = nullptr, *mcv = nullptr;
    int *mci = nullptr, *mnxt = nullptr, *mpos = nullptr;
    int last_N = 0, last_a = 0;                  // the last speculative cycle: verify rows and accepted drafts (spec_trim_to)
    int mtp_next_tok = -1;                       // prefill hook: the token that follows the chunk's last row (-1: skip that row)
    const MtpWeights& MW() const { return m.mtp; }
    const Layer& LY(int il) const { return il < c.n_layers ? m.layers[il] : m.mtp.layer; }
    bool mtp_alloc(std::string& err) {
        const size_t N = Nmax;
        return alloc(mE, N * D, err) && alloc(mcat, N * 2 * D, err) && alloc(mout, N * D, err) && alloc(mrow, D, err) && alloc(mlog, c.V, err) && alloc(mcv, 64, err) && alloc(mci, 64, err) && alloc(mnxt, N, err) && alloc(mpos, 1, err);
    }
    void mtp_free() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(mE); f(mcat); f(mout); f(mrow); f(mlog); f(mcv); f(mci); f(mnxt); f(mpos);
        mtp_on = false;
    }
    // one MTP layer pass over N rows: row i has the hidden X[i] (the trunk's pre-norm residual when trunk_norm, else the MTP's own previous output), the token nxt[i] that follows it, and sits at the
    // position *dpos + i of the MTP cache.  Leaves the layer output (after final_layernorm) in mout [N][D]; clobbers x, h, cur and the layer scratch.
    void mtp_run(const float* X, bool trunk_norm, const int* nxt, int N, const int* dpos, int pos0 = 0) {   // pos0: the cache position of row 0 (the expanded-form prefill attention needs it; decode rows are single or a few and use d_pos)
        const MtpWeights& W = m.mtp;
        gpu::embed_s8k(m.embed.p, D, nxt, N, mE, st);
        gpu::mtp_cat(mE, X, trunk_norm ? m.final_norm : nullptr, W.enorm, W.hnorm, c.eps, mcat, N, D, st);
        Act a = make_act(mcat, N, 2 * D, false, 0);
        gemv(W.eh, a, N, x, D, false);
        int* save = d_pos;
        d_pos = const_cast<int*>(dpos);
        h_ready = false;
        layer(c.n_layers, N, pos0);
        h_ready = false;
        d_pos = save;
        gpu::rmsnorm(x, W.final_ln, c.eps, mout, N, D, st);
    }
    // the prefill hook of forward(): MTP cache rows for the rows of this chunk (the last one only when the token after it is known)
    void mtp_prefill_rows(const int* hids, int N, int pos0) {
        const int rows = mtp_next_tok >= 0 ? N : N - 1;
        if (rows <= 0) return;
        std::vector<int> nx(rows);
        for (int i = 0; i < rows; ++i) nx[i] = i + 1 < N ? hids[i + 1] : mtp_next_tok;
        cudaMemcpyAsync(mnxt, nx.data(), rows * sizeof(int), cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);   // nx dies with this frame
        mtp_run(x, true, mnxt, rows, d_pos, pos0);
    }
    // the same for a layer-major span (forward_span): xs holds the trunk's pre-norm residual of every row of the span.  pos0 = cache position of row 0, next_tok = the token after the span (-1: none, the last row is skipped)
    void mtp_span_rows(const int* hids, int N, int pos0, int next_tok) {
        const int rows = next_tok >= 0 ? N : N - 1;
        if (rows <= 0) return;
        for (int t0 = 0; t0 < rows; t0 += Nmax) {
            const int n = std::min(Nmax, rows - t0);
            std::vector<int> nx(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) nx[static_cast<size_t>(i)] = t0 + i + 1 < N ? hids[t0 + i + 1] : next_tok;
            cudaMemcpyAsync(mnxt, nx.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, st);
            const int hp = pos0 + t0;
            cudaMemcpyAsync(mpos, &hp, sizeof(int), cudaMemcpyHostToDevice, st);
            cudaStreamSynchronize(st);   // nx and hp die with this frame
            mtp_run(xs + static_cast<size_t>(t0) * D, true, mnxt, n, mpos, pos0 + t0);
        }
    }
    // draft K tokens for the next block: ids[1..K] and the q records; the anchor row of the last update pass (row a of mout) starts the chain.  d_pos = the position of the anchor token.
    void mtp_draft(int K) {
        if (K <= 0) { gpu::mtp_setk(spec.state(), 0, st); return; }
        gpu::mtp_gather(mout, spec.state(), -1, D, mrow, st);
        for (int j = 1; j <= K; ++j) {
            if (m.mtp.dhead) {   // low-bit copy of the head finds the 64 candidates, the exact head rows re-score them
                gemv(m.mtp.dhead, Act{mrow, false}, 1, mlog, c.V, false);
                gpu::topk_rows(mlog, 1, c.V, c.V, 64, mcv, mci, st);
                gpu::mtp_pick_rr(spec.cfg_dev(), spec.state(), j - 1, mcv, mci, m.head.p, D, mrow, ids, const_cast<int*>(spec.q_tok()), const_cast<float*>(spec.q_p()), const_cast<int*>(spec.q_n()), st);
            } else {
                gemv(m.head, Act{mrow, false}, 1, mlog, c.V, false);
                gpu::topk_rows(mlog, 1, c.V, c.V, 64, mcv, mci, st);
                gpu::mtp_pick(spec.cfg_dev(), spec.state(), j - 1, mcv, mci, ids, const_cast<int*>(spec.q_tok()), const_cast<float*>(spec.q_p()), const_cast<int*>(spec.q_n()), st);
            }
            if (j < K) {
                gpu::mtp_pos(d_pos, j - 1, mpos, st);
                mtp_run(mrow, false, ids + j, 1, mpos);
                cudaMemcpyAsync(mrow, mout, D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        gpu::mtp_setk(spec.state(), K, st);
    }
    // adaptive K: per-slot acceptance EMAs (P(slot j accepted | slots before it accepted)); K maximises tokens per verify over the modelled cost
    float m_alpha[9] = {0.85f, 0.65f, 0.50f, 0.40f, 0.35f, 0.30f, 0.30f, 0.30f, 0.30f};
    int m_probe = 0;
    // measured cycle times: m_ms[N] = mean wall time of a steady cycle (N verify rows, N - 1 drafts for the next block), after the two first uses of its graph; the controller explores each N a few times,
    // then uses the measurements instead of the cost model (so it fits the box, the tier and the weights it runs with)
    double m_ms[10] = {};
    int m_ms_n[10] = {};
    double prof_verify[10] = {}, prof_update[10] = {}, prof_draft[10] = {};   // STRATA_L32_MTP_PROF: GPU ms of verify + accept + rollback / the MTP update pass / the K draft steps, summed per verify length
    long prof_n[10] = {};
    int kCalSkip = 2, kCalNeed = 6;   // samples skipped / needed per verify length; fewer under a tier store (the calibration there costs seconds per sample)
    double m_plain_ms = 0;            // a plain decode step (forward() of one token, with the lookahead prefetch), measured on the synthetic request; 0: not measured
    bool plain_enabled = true;        // STRATA_L32_MTP_PLAIN=0 switches the plain path off
    bool kCalMedian = false;          // under a tier store: the steady samples of a verify length are few (3), so the table takes their median (one slow streamed cycle must not set the K policy for the whole process)
    double m_samp[10][8] = {};
    // a plain decode step is a subset of a K = 0 cycle (the same trunk pass plus top-k, accept and the MTP update), so a measured plain step above the 1-row cycle is a measurement artefact
    // (cold or unrepresentative expert traffic of the synthetic request): the K = 0 price is then the 1-row cycle, which is what the controller used before the plain path existed
    // Online table (greedy requests under a tier store only).  The calibration runs a 40-token synthetic request: on a card whose pool is large against that request's footprint its cycles hit the pool
    // and cost the same for 1 to 4 rows, while the cycles of real text miss more the more rows they verify (measured: A4000 pool 2042 slots, table within 10 % of the real cost; R9700 / RTX 5090 pool
    // 5342 slots: rows 4-5 priced 37 ms against 56-70 ms real).  So the greedy requests learn the real cost: every steady cycle (and every plain step) moves its entry of m_ms_g / m_plain_g, which start
    // as the calibrated table.  The ids of a greedy request do not depend on K (every fixed-K arm of the A4000 run equals the plain ids), so learning cannot change an output; sampled requests keep the
    // frozen table (m_ms), so a seeded run does not depend on the requests before it.  STRATA_L32_MTP_ONLINE=1 switches it on (off by default: with the floor seed it measured 1.2-1.4 % below the floor alone on the R9700, its learned row 2 settles above the real cost and moves K around).
    bool tier_store = false;
    bool online_ok = true;
    double m_ms_g[10] = {};
    double m_plain_g = 0;
    int g_cycles = 0;   // cycles of the current request (the first ones are cold and are not learned from)
    bool g_on() const { return online_ok && tier_store && sp.adaptive && sp.temp == 0.0f && m_force_k < 0 && m_ms_g[1] > 0; }
    double msv(int n) const { return g_on() ? m_ms_g[n] : m_ms[n]; }
    static void ema(double& est, double ms) {
        if (est <= 0 || ms <= 0) return;
        ms = std::min(std::max(ms, 0.5 * est), 2.5 * est);   // one stalled cycle must not move an entry by more than 15 % x 1.5
        est = 0.85 * est + 0.15 * ms;
    }
    double plain_cost_ms() const {
        const bool g = g_on();
        const double pl = g ? m_plain_g : m_plain_ms, r1 = g ? m_ms_g[1] : m_ms[1];
        return pl > 0 && r1 > 0 ? std::min(pl, r1) : (pl > 0 ? pl : r1);
    }
    void mtp_cycle_time(int N, int Knext, double ms) {
        if (N < 1 || N > 9) return;
        if (g_on()) ++g_cycles;
        if (N - 1 == Knext && m_ms_n[N] >= kCalNeed) {   // the calibrated table is frozen once complete; the online copy follows the real cycles
            if (g_on() && g_cycles > 2) ema(m_ms_g[N], ms);
            return;
        }
        if (N - 1 != Knext || m_ms_n[N] >= kCalNeed) return;
        const int n = m_ms_n[N]++;

        if (n < kCalSkip) return;
        if (kCalMedian && n - kCalSkip < 8) {
            const int k = n - kCalSkip + 1;
            m_samp[N][k - 1] = ms;
            double t[8];
            for (int i = 0; i < k; ++i) t[i] = m_samp[N][i];
            std::sort(t, t + k);
            m_ms[N] = (k & 1) ? t[k / 2] : 0.5 * (t[k / 2 - 1] + t[k / 2]);
            return;
        }
        m_ms[N] = (n == kCalSkip) ? ms : (m_ms[N] * (n - kCalSkip) + ms) / (n - kCalSkip + 1);
    }
    // L32-LONG: the cycle times above are measured at the context of the calibration (about 60 positions).  The attention part of a verify of N rows grows with the context (N times the work of one
    // row, measured: 256K, 5 rows = 4.75 x one row), so the table is corrected for the current position: m_slope[N] = ms per cached position of a verify of N rows, measured at two contexts when the
    // controller is calibrated.  Zero (no correction) when the reservation is below 4096 positions or the calibration is off.
    double m_slope[10] = {};
    int m_cal_ctx = 64;
    int m_force_k = -1;   // calibration: the K every cycle uses
    // Tier store (decode over the host-to-device link): a verify row touches more distinct experts and every one is a demand miss, so the verify cost grows steeply with K (RTX 5090 + PF_VERIFY 4, real text,
    // fixed K: 1 -> 121.3, 2 -> 115.3, 3 -> 96, 4 -> 81 tok/s) while the start-up calibration (a 40-token synthetic request that mostly hits the pool) prices the 3..5-row verifies far too low and the adaptive
    // controller then picks K = 3..4 (112 tok/s at --chunk 256, below plain decode).  The adaptive controller therefore chooses between plain decode and K = 1 only there (STRATA_L32_MTP_TIER_KMAX=N raises the cap).
    int k_cap() const {
        static const int v = [] { const char* e = std::getenv("STRATA_L32_MTP_TIER_KMAX"); return e && e[0] ? std::max(1, std::atoi(e)) : 1; }();
        return tier_store ? std::min(sB, v) : sB;
    }
    int mtp_select_k() {
        if (m_force_k >= 0) return std::min(m_force_k, sB);
        if (!sp.adaptive) return sB;
        if (sp.mtp_calibrate)
            for (int K = 0; K <= k_cap(); ++K)
                if (m_ms_n[K + 1] < kCalNeed && !(K == 0 && sB < 1)) return K;   // explore: every verify length gets its steady-state samples
        const bool cal = sp.mtp_calibrate && m_ms_n[1] >= kCalNeed && m_ms[1] > 0;
        const double dctx = std::max(0, E.pos_ - m_cal_ctx);   // positions beyond the calibration context
        const double base1 = cal ? plain_cost_ms() + m_slope[1] * dctx : 1.0;   // what K = 0 really costs: a plain step (with prefetch) when it was measured, never more than the 1-row cycle
        double best = 1.0, prod = 1.0, toks = 1.0, cost1 = 1.0;
        int bk = 0;
        for (int K = 1; K <= k_cap(); ++K) {
            prod *= m_alpha[K - 1];
            toks += prod;
            const double cost = cal && msv(K + 1) > 0 ? (msv(K + 1) + m_slope[K + 1] * dctx) / base1 : sp.mtp_verify_cost[std::min(K + 1, 8)] + K * sp.mtp_step_cost;
            if (K == 1) cost1 = cost;
            const double sp_up = toks / cost;
            if (sp_up > best) { best = sp_up; bk = K; }
        }
        if (bk == 0) {   // plain decode steps carry no acceptance information: probe now and then, rarely enough that the probes (cost1 - 1 extra plain steps each) cost at most ~1 %
            const int every = std::max(12, static_cast<int>(std::ceil(100.0 * std::max(0.0, cost1 - 1.0))));
            if (++m_probe >= every) { m_probe = 0; return 1; }
        } else m_probe = 0;
        return bk;
    }
    // true when the calibrated model, started from the priors of a request, says no K >= 1 beats a plain decode step: the request then runs plain
    bool mtp_plain_wins() const {
        if (!plain_enabled || m_plain_ms <= 0 || !sp.adaptive || sp.temp > 0.0f || m_force_k >= 0) return false;
        if (!(sp.mtp_calibrate && m_ms_n[1] >= kCalNeed && m_ms[1] > 0)) return false;
        double prod = 1.0, toks = 1.0;
        const float prior[9] = {0.85f, 0.65f, 0.50f, 0.40f, 0.30f, 0.30f, 0.30f, 0.30f, 0.30f};
        for (int K = 1; K <= k_cap(); ++K) {
            prod *= prior[K - 1];
            toks += prod;
            if (msv(K + 1) > 0 && toks / (msv(K + 1) / plain_cost_ms()) > 1.0) return false;
        }
        return true;
    }
    void mtp_update(int drafted, int accepted) {
        for (int j = 0; j < drafted && j <= accepted; ++j) m_alpha[j] = 0.92f * m_alpha[j] + 0.08f * (accepted > j ? 1.0f : 0.0f);
    }
    int h_K = 0;
    int* d_uniq = nullptr;                       // diagnostics: per MoE layer, the sum over verify steps of the distinct routed experts of the batch
    long uniq_calls = 0;
    bool uniq_on = false;
    // profiling: event marks between sections
    enum Lab { L_EMBED, L_KDA_PROJ, L_KDA_REC, L_KDA_OUT, L_MLA_PROJ, L_MLA_ATT, L_MLA_OUT, L_DENSE, L_ROUTER, L_SHARED, L_MOE_GU, L_MOE_DN, L_HEAD, L_N };
    static constexpr const char* kLabName[L_N] = {"embedding", "KDA projections", "KDA recurrence", "KDA o_proj", "MLA projections", "MLA attention", "MLA out + dense", "dense MLP",
                                                  "router", "shared expert", "routed W_gu", "routed act + W_dn + combine", "final norm + lm_head"};
    std::vector<cudaEvent_t> evp;
    std::vector<int> evlab;
    int nev = 0;
    double acc[L_N] = {};
    long n_fwd = 0, n_tok = 0;
    void mark(int lab) {
        if (!E.opt.profile) return;
        if (nev >= static_cast<int>(evp.size())) { cudaEvent_t e; cudaEventCreate(&e); evp.push_back(e); evlab.push_back(0); }
        cudaEventRecord(evp[nev], st);
        evlab[nev++] = lab;
    }
    void prof_collect(int ntok) {
        if (!E.opt.profile) return;
        for (int i = 1; i < nev; ++i) { float ms = 0; cudaEventElapsedTime(&ms, evp[i - 1], evp[i]); acc[evlab[i]] += ms; }
        nev = 0;
        ++n_fwd;
        n_tok += ntok;
    }

    StageCtx(Ling32Engine& e, GpuModel& mm, int dev, int lf, int ll) : E(e), m(mm), c(mm.cfg), device(dev), layer_first(lf), layer_last(ll), has_embed(lf == 0), has_head(ll == mm.cfg.n_layers) {}

    // ---- scratch regrow (EngineOptions::scratch_regrow, tier B / C with lazy KV).  Every buffer whose size follows the number of rows lives in a ScratchSet.  The `dec` set (decode_rows rows) is always resident;
    // the `big` set (rows of the prompt chunk, up to max_tokens) exists only while a prompt is prefilled: a decode-sized forward frees it and the store regrows its dynamic pool into the memory
    // (trim_scratch), the next prompt allocates it again (ensure_rows; a failed allocation makes the store release pool chunks, see alloc_bytes).  The members x, h, ... always mirror the ACTIVE set (scr_bind).
#define L32_SCR_PTRS(X) X(x) X(h) X(cur) X(proj) X(qn) X(kn) X(vc) X(ko) X(beta) X(q) X(q_lat) X(q_lat_n) X(ckv) X(qabs) X(ctx) X(av) X(gate) X(g) X(u) X(a) X(rlog) X(rw) X(gu) X(ye) X(logits) X(ysh) X(kscr) \
    X(h_prelude) X(loop_states[0]) X(loop_states[1]) X(loop_keys) X(loop_msg_a) X(loop_msg_m) X(loop_cat) X(loop_z) X(loop_gain) X(loop_forget) X(loop_gated) \
    X(ridx) X(ids) X(actp) X(q8[0]) X(q8[1]) X(fa[0]) X(fa[1]) X(mla_ws) X(mla_exp_ws) X(hx_ws) X(la_u) X(la_logits) X(la_f) X(la_q8) X(snap[0]) X(snap[1]) X(snap[2]) X(snap[3]) X(snap[4]) X(snap[5])
    struct ScratchSet {
        void* p[64] = {};
        int rows = 0, lrows = 0;
        size_t kscr_floats = 0, mla_ws_bytes = 0, mla_exp_ws_bytes = 0, hx_ws_bytes = 0;
        gpu::MoeTcWork tcw;
    };
    ScratchSet dec_set, big_set;
    int rows_cur = 0;            // rows of the active set
    int lrows_full = 0;          // the logits rows the options ask for at max_tokens rows (the active set may hold fewer)
    bool regrow_on = false;      // two sets in use
    bool big_valid = false;      // the big set is allocated
    void scr_save(ScratchSet& s) const {
        static_assert(kRing == 6, "L32_SCR_PTRS lists the six snapshot buffers");
        int i = 0;
#define X(m) s.p[i++] = static_cast<void*>(m);
        L32_SCR_PTRS(X)
#undef X
        s.rows = rows_cur; s.lrows = lrows; s.kscr_floats = kscr_floats; s.mla_ws_bytes = mla_ws_bytes; s.mla_exp_ws_bytes = mla_exp_ws_bytes; s.hx_ws_bytes = hx_ws_bytes; s.tcw = tcw;
    }
    void scr_bind(const ScratchSet& s) {
        int i = 0;
#define X(m) m = static_cast<std::remove_reference_t<decltype(m)>>(s.p[i++]);
        L32_SCR_PTRS(X)
#undef X
        rows_cur = s.rows; lrows = s.lrows; kscr_floats = s.kscr_floats; mla_ws_bytes = s.mla_ws_bytes; mla_exp_ws_bytes = s.mla_exp_ws_bytes; hx_ws_bytes = s.hx_ws_bytes; tcw = s.tcw;
    }
    void scr_free(ScratchSet& s) {
        for (void*& q : s.p) if (q) { cudaFree(q); q = nullptr; }
        gpu::moe_tc_free(s.tcw);
        s = ScratchSet{};
    }
    // a new set of `rows` rows; the active members are left as they were
    bool scratch_make(int rows, ScratchSet& out, std::string& err) {
        ScratchSet prev;
        scr_save(prev);
        scr_bind(ScratchSet{});
        const bool ok = scratch_body(static_cast<size_t>(rows), err);
        if (ok) scr_save(out);
        else { ScratchSet part; scr_save(part); scr_free(part); }
        scr_bind(prev);
        return ok;
    }
    void sync_streams() { cudaStreamSynchronize(st); cudaStreamSynchronize(la); cudaStreamSynchronize(st2); }
    // the active set must hold `n` rows (a prefill-sized forward): allocate / enlarge the big set
    bool ensure_rows(int n, std::string& err) {
        if (!regrow_on || n <= rows_cur) return true;
        const int want = std::min(Nmax, ((n + 127) / 128) * 128);
        sync_streams();
        static const bool force_release = [] { const char* f = std::getenv("STRATA_L32_KV_FORCE_RELEASE"); return f && f[0] == '1'; }();   // tests: the big set always takes at least one chunk of pool slots
        if (force_release && E.provider_) E.provider_->release_bytes(1);
        if (big_valid) { scr_bind(dec_set); scr_free(big_set); big_valid = false; }
        if (!scratch_make(want, big_set, err)) return false;
        scr_bind(big_set);
        big_valid = true;
        return true;
    }
    // a decode-sized forward is coming: back to the small set, free the big one and the span rows, let the store take the memory
    void trim_scratch() {
        if (!regrow_on || !big_valid) return;
        sync_streams();
        scr_bind(dec_set);
        scr_free(big_set);
        big_valid = false;
        if (xs) { cudaFree(xs); xs = nullptr; }
        if (ids_sp) { cudaFree(ids_sp); ids_sp = nullptr; }
        xs_rows = 0;
        h_ready = false;
        if (E.provider_) E.provider_->grow_bytes(~static_cast<size_t>(0));
    }

    // lazy KV / scratch regrow: before an allocation, make room in the pool if the card has less than BYTES + a margin free (STRATA_L32_ALLOC_MARGIN_MB, default 0 = off: only STRATA_L32_REGROW_TRACE=1 prints the checks): the store releases whole chunks of pool
    // slots for the shortfall.  Waiting for cudaMalloc to fail is not enough where the driver over-commits (Windows WDDM pages the allocation to shared system memory instead of failing, and the kernels then
    // read it over PCIe: a 33K-token prompt took 600 s instead of 100 s on a 12 GB card); the failure retry below stays as the backstop.
    void make_room(size_t bytes) {
        if (!E.provider_ || E.opt.kv_init_ctx <= 0) return;
        static const size_t margin = [] { const char* e = std::getenv("STRATA_L32_ALLOC_MARGIN_MB"); return static_cast<size_t>(e && e[0] ? std::max(0, std::atoi(e)) : 0) * 1048576ull; }();
        static const bool trace = [] { const char* f = std::getenv("STRATA_L32_REGROW_TRACE"); return f && f[0] == '1'; }();
        if (margin == 0 && !trace) return;   // default: off, exactly the old behaviour (the failure retry below is the only release; a margin of 256 MiB cost 1-3 % of prefill and decode on a Linux 5070 and never fired on Windows, where the planner headroom is the fix)
        static int n_print = 0;   // the first checks of a process are always printed (one short line each, at most 4): the numbers cudaMemGetInfo gives are what decides whether the pool makes room
        for (int t = 0; t < 64; ++t) {
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void)cudaGetLastError(); return; }
            const bool low = fr < bytes + margin;
            if ((trace && bytes >= (8u << 20)) || (n_print < 4 && bytes >= (8u << 20))) { ++n_print; std::printf("[make_room] alloc %.1f MiB, card free %.0f of %.0f MiB, margin %.0f MiB: %s\n", bytes / 1048576.0, fr / 1048576.0, tot / 1048576.0, margin / 1048576.0, low ? "releasing pool chunks" : "room"); }
            if (!low) return;
            if (E.provider_->release_bytes(bytes + margin - fr) == 0) { if (trace) std::printf("[make_room] the pool has nothing more to give\n"); return; }
        }
    }

    // one cudaMalloc; with a tier store attached (lazy KV / scratch regrow) a failure makes the store release whole chunks of pool slots and the allocation is tried again
    bool alloc_bytes(void** pp, size_t bytes, const char* what, std::string& err) {
        if (std::getenv("STRATA_L32_TRACE")) std::fprintf(stderr, "ling32: alloc %.1f MiB\n", bytes / 1048576.0);
        static const bool inject = [] { const char* f = std::getenv("STRATA_L32_LAZY_OOM"); return f && f[0] == '1'; }();   // test hook: the first allocation after the store is attached fails once, so the release-and-retry path runs
        cudaError_t e = cudaSuccess;
        if (inject && E.provider_ && E.opt.kv_init_ctx > 0 && !oom_injected) { oom_injected = true; e = cudaErrorMemoryAllocation; }
        else { make_room(bytes); e = cudaMalloc(pp, bytes); }
        // lazy latent KV: the tier store gave all the room the cache did not need to its pool; a later allocation (the prompt span's buffers, the prefill scratch, ...) takes chunks of pool slots back instead of failing
        for (int t = 0; e == cudaErrorMemoryAllocation && E.provider_ && E.opt.kv_init_ctx > 0 && t < 64; ++t) {
            (void)cudaGetLastError();
            if (E.provider_->release_bytes(bytes) == 0) break;
            e = cudaMalloc(pp, bytes);
        }
        return cu(e, what, err);
    }
    template <class T> bool alloc(T*& p, size_t n, std::string& err) { return alloc_bytes(reinterpret_cast<void**>(&p), n * sizeof(T), "cudaMalloc", err); }

    // the row-dependent buffers of N rows (into the members; scratch_make / init save them into a set)
    bool scratch_body(size_t N, std::string& err) {
        const EngineOptions& o = E.opt;
        rows_cur = static_cast<int>(N);
        lrows = o.logits_rows > 0 ? std::min<int>(o.logits_rows, static_cast<int>(N)) : static_cast<int>(N);
        bool ok = alloc(x, N * D, err) && alloc(h, N * D, err) && alloc(cur, N * D, err) && alloc(proj, N * 5 * C, err) && alloc(qn, N * C, err) && alloc(kn, N * C, err) &&
                  alloc(vc, N * C, err) && alloc(ko, N * C, err) && alloc(beta, N * c.H, err) && alloc(q, N * c.mla_q_dim(), err) && alloc(ckv, N * c.mla_latent_vals(), err) &&
                  alloc(qabs, N * c.H * c.kv_lora, err) && alloc(ctx, N * c.H * c.kv_lora, err) && alloc(av, N * c.H * c.vhead, err) && alloc(gate, N * c.H, err) &&
                  alloc(g, N * std::max(c.I_dense, c.I_shared), err) && alloc(u, N * std::max(c.I_dense, c.I_shared), err) && alloc(a, N * std::max(c.I_dense, c.I_shared), err) &&
                  alloc(rlog, N * c.n_exp, err) && alloc(ridx, N * c.top_k, err) && alloc(rw, N * c.top_k, err) && alloc(gu, N * c.top_k * 2 * c.I_moe, err) &&
                  alloc(ye, N * c.top_k * D, err) && alloc(logits, static_cast<size_t>(lrows) * c.V, err) && alloc(ids, N, err);
        if (!ok) return false;
        if (c.q_lora > 0) {
            if (!alloc(q_lat, N * c.q_lora, err) || !alloc(q_lat_n, N * c.q_lora, err)) return false;
        }
        if (c.is_looped()) {
            const int core_len = c.loop_core_len();
            if (core_len > 64) { err = "loop core length exceeds kernel limit (64)"; return false; }
            if (!alloc(h_prelude, N * D, err) || !alloc(loop_states[0], static_cast<size_t>(core_len) * N * D, err) ||
                (c.loop_passes > 2 && !alloc(loop_states[1], static_cast<size_t>(core_len) * N * D, err)) ||
                !alloc(loop_keys, static_cast<size_t>(core_len) * N * D, err) || !alloc(loop_msg_a, N * D, err) ||
                !alloc(loop_msg_m, N * D, err) || !alloc(loop_cat, N * 2 * D, err) || !alloc(loop_z, N * c.loop_gate_rank, err) ||
                !alloc(loop_gain, N * D, err) || !alloc(loop_forget, N * D, err) || !alloc(loop_gated, N * D, err))
                return false;
        }
        if (o.kda_par && o.kda_chunked && static_cast<int>(N) > o.kda_seq_max_n) {
            kscr_floats = gpu::kda_chunk_scratch_floats(static_cast<int>(N), c.H, c.hd);
            if (!alloc_bytes(reinterpret_cast<void**>(&kscr), kscr_floats * sizeof(float), "cudaMalloc (KDA chunk scratch)", err)) return false;
        }
        if (!alloc_bytes(&actp, N * c.top_k * c.I_moe * sizeof(float), "cudaMalloc", err)) return false;
        for (int s = 0; s < 2; ++s)
            if (!alloc_bytes(reinterpret_cast<void**>(&q8[s]), N * Kmax / 64 * sizeof(gpu::Q8Blk), "cudaMalloc", err) || !alloc(fa[s], N * Kmax, err)) return false;
        if (o.mla_kernel > 0) {
            mla_ws_bytes = gpu::mla_attn_fast_workspace(static_cast<int>(N), c.H, c.nope, c.rope, c.kv_lora, o.max_ctx, o.latent, o.mla_kernel);
            if (o.mla_prefill_kernel > 0) mla_ws_bytes = std::max(mla_ws_bytes, gpu::mla_attn_fast_workspace(static_cast<int>(N), c.H, c.nope, c.rope, c.kv_lora, o.max_ctx, o.latent, o.mla_prefill_kernel));
            if (mla_ws_bytes && !alloc_bytes(&mla_ws, mla_ws_bytes, "cudaMalloc (MLA split-K scratch)", err)) return false;
        }
#if defined(STRATA_USE_HIP)
        if (o.mla_hipx && (o.latent == LatentFmt::F32 || o.latent == LatentFmt::F16X2) && gpu::mla_exph_ok(c.nope, c.rope, c.vhead, c.kv_lora)) {
            hx_ws_bytes = gpu::mla_exph_workspace_bytes(static_cast<int>(N), c.H, o.mla_hipx_slab);
            if (!alloc_bytes(&hx_ws, hx_ws_bytes, "cudaMalloc (expanded MLA workspace)", err)) return false;
        }
#else
        if (o.mla_expanded && o.latent == LatentFmt::F32 && o.age_recent == 0 && gpu::mla_exp_ok(c.nope, c.rope, c.vhead, c.kv_lora)) {
            mla_exp_ws_bytes = gpu::mla_exp_workspace_bytes(static_cast<int>(N), c.H, o.mla_exp_slab);
            if (!alloc_bytes(&mla_exp_ws, mla_exp_ws_bytes, "cudaMalloc (expanded MLA workspace)", err)) return false;
        }
#endif
        if (!alloc(ysh, N * D, err)) return false;
        if (o.tc_moe_min_n > 0 && !gpu::moe_tc_alloc(tcw, static_cast<int>(N) * c.top_k, c.n_exp)) { err = "cudaMalloc (grouped MoE work)"; return false; }
        if (o.lookahead) {
            for (int r = 0; r < kRing; ++r)
                if (!alloc(snap[r], N * D, err)) return false;
            if (!alloc(la_u, N * D, err) || !alloc(la_logits, N * c.n_exp, err) || !alloc(la_f, N * D, err) || !alloc_bytes(reinterpret_cast<void**>(&la_q8), N * D / 64 * sizeof(gpu::Q8Blk), "cudaMalloc", err)) return false;
        }
        return true;
    }


    bool init(std::string& err) {
        const EngineOptions& o = E.opt;
        if (!cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream", err);
        cu(cudaStreamCreateWithFlags(&la, cudaStreamNonBlocking), "stream", err);
        cu(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking), "stream", err);
        cu(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "event", err);
        cu(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "event", err);
        cu(cudaEventCreateWithFlags(&ev_sh, cudaEventDisableTiming), "event", err);
        Nmax = o.max_tokens;
        lrows_full = o.logits_rows > 0 ? std::min<int>(o.logits_rows, Nmax) : Nmax;
        D = c.D;
        C = c.kda_channels();
        Kmax = std::max({D, C, c.I_dense, c.I_shared, c.H * c.vhead, c.q_lora});
        if (!cu(cudaMalloc(reinterpret_cast<void**>(&ecnt), 32 * sizeof(int)), "cudaMalloc", err) || !cu(cudaMemset(ecnt, 0, 32 * sizeof(int)), "cudaMemset", err)) return false;
        bool ok = cu(cudaMalloc(reinterpret_cast<void**>(&rcnt), 16 * sizeof(unsigned int)), "cudaMalloc", err) && cu(cudaMemset(rcnt, 0, 16 * sizeof(unsigned int)), "cudaMemset", err);
        if (!ok) return false;
        if (c.q_lora > 0) {
            if (!alloc(q_lat, N * c.q_lora, err) || !alloc(q_lat_n, N * c.q_lora, err)) return false;
        }
        if (c.is_looped()) {
            const int core_len = c.loop_core_len();
            if (core_len > 64) { err = "loop core length exceeds kernel limit (64)"; return false; }
            if (!alloc(h_prelude, N * D, err) || !alloc(loop_states[0], static_cast<size_t>(core_len) * N * D, err) ||
                (c.loop_passes > 2 && !alloc(loop_states[1], static_cast<size_t>(core_len) * N * D, err)) ||
                !alloc(loop_keys, static_cast<size_t>(core_len) * N * D, err) || !alloc(loop_msg_a, N * D, err) ||
                !alloc(loop_msg_m, N * D, err) || !alloc(loop_cat, N * 2 * D, err) || !alloc(loop_z, N * c.loop_gate_rank, err) ||
                !alloc(loop_gain, N * D, err) || !alloc(loop_forget, N * D, err) || !alloc(loop_gated, N * D, err))
                return false;
        }
        if ((o.latent == LatentFmt::Q8 || o.latent == LatentFmt::F16X2) && o.mla_kernel <= 0) { err = "the Q8 / f16x2 latent caches need the shared MLA kernel (--mla-kernel simt|tc), not the original attention kernel"; return false; }
#if !defined(STRATA_USE_HIP)
        if (o.latent == LatentFmt::F16X2) { err = "--latent f16x2 is the AMD WMMA kernel's cache format (gfx11 / gfx12 builds only)"; return false; }
#endif
#if defined(STRATA_USE_HIP)
        if (o.mla_hipx && (o.latent == LatentFmt::F32 || o.latent == LatentFmt::F16X2) && gpu::mla_exph_ok(c.nope, c.rope, c.vhead, c.kv_lora)) {
            hx_wk.assign(c.n_layers + 1, nullptr);   // + the MTP layer (index n_layers): its prefill chunks take the expanded form too (the NVIDIA build_mla_expanded does the same)
            hx_wv.assign(c.n_layers + 1, nullptr);
            const size_t nw = static_cast<size_t>(c.H) * c.nope * c.kv_lora, nv = static_cast<size_t>(c.H) * c.vhead * c.kv_lora;
            for (int il = layer_first; il < layer_last; ++il) {
                if (!c.is_mla(il)) continue;
                if (!cu(cudaMalloc(reinterpret_cast<void**>(&hx_wk[il]), nw * 2), "cudaMalloc (wk16)", err) || !cu(cudaMalloc(reinterpret_cast<void**>(&hx_wv[il]), nv * 2), "cudaMalloc (wv16)", err)) return false;
                gpu::mla_exph_convert_weights(m.layers[il].mla.wk_b, nw, hx_wk[il], st);
                gpu::mla_exph_convert_weights(m.layers[il].mla.wv_b, nv, hx_wv[il], st);
            }
            if (m.mtp.loaded && layer_last == c.n_layers) {
                if (!cu(cudaMalloc(reinterpret_cast<void**>(&hx_wk[c.n_layers]), nw * 2), "cudaMalloc (wk16, MTP)", err) || !cu(cudaMalloc(reinterpret_cast<void**>(&hx_wv[c.n_layers]), nv * 2), "cudaMalloc (wv16, MTP)", err)) return false;
                gpu::mla_exph_convert_weights(m.mtp.layer.mla.wk_b, nw, hx_wk[c.n_layers], st);
                gpu::mla_exph_convert_weights(m.mtp.layer.mla.wv_b, nv, hx_wv[c.n_layers], st);
            }
            cudaStreamSynchronize(st);
        }
#else
#endif
        if (!alloc(d_pos, 1, err) || !alloc(d_rdelta, 1, err) || !cu(cudaMallocHost(reinterpret_cast<void**>(&h_pos), sizeof(int)), "pinned", err)) return false;
        cudaMemset(d_rdelta, 0, sizeof(int));
        // the row-dependent scratch (see ScratchSet): decode_rows rows while scratch_regrow keeps a second, big set for the prompts, else max_tokens rows
        regrow_on = o.scratch_regrow && o.decode_rows >= 1 && o.decode_rows < Nmax;
        if (!scratch_body(static_cast<size_t>(regrow_on ? o.decode_rows : Nmax), err)) return false;
        scr_save(dec_set);
        // state
        S_sz = static_cast<size_t>(c.H) * c.hd * c.hd;
        hist_sz = static_cast<size_t>(3) * C * 3;
        const int ns = c.is_looped() ? c.n_slots() : c.n_layers;
        S.assign(static_cast<size_t>(ns), nullptr);
        hist.assign(static_cast<size_t>(ns), nullptr);
        cache.assign(static_cast<size_t>(ns), nullptr);
        if (c.is_looped()) {
            n_kda = c.n_kda_slots();
        } else {
            for (int il = layer_first; il < layer_last; ++il) n_kda += c.is_mla(il) ? 0 : 1;
        }
        if (!alloc(S_pool, S_sz * n_kda, err) || !alloc(hist_pool, hist_sz * n_kda, err)) return false;
        const int kv0 = (o.kv_init_ctx > 0 && o.kv_init_ctx < o.max_ctx && o.age_recent == 0) ? o.kv_init_ctx : o.max_ctx;   // lazy latent KV (tier B / C): the initial rows
        kv_cap_l.assign(static_cast<size_t>(ns) + 1, 0);
        int k = 0;
        if (c.is_looped()) {
            for (int s = 0; s < ns; ++s) {
                if (c.slot_is_mla(s)) {
                    if (!cu(cudaMalloc(&cache[static_cast<size_t>(s)], latent_layer_bytes(o.latent, kv0, c.kv_lora, c.rope)), "cudaMalloc (latent cache)", err)) return false;
                    kv_cap_l[static_cast<size_t>(s)] = kv0;
                } else {
                    S[static_cast<size_t>(s)] = S_pool + S_sz * k;
                    hist[static_cast<size_t>(s)] = hist_pool + hist_sz * k;
                    ++k;
                }
            }
        } else {
            for (int il = layer_first; il < layer_last; ++il) {
                if (c.is_mla(il)) {
                    if (!cu(cudaMalloc(&cache[il], latent_layer_bytes(o.latent, kv0, c.kv_lora, c.rope)), "cudaMalloc (latent cache)", err)) return false;
                    kv_cap_l[il] = kv0;
                } else {
                    S[il] = S_pool + S_sz * k;
                    hist[il] = hist_pool + hist_sz * k;
                    ++k;
                }
            }
        }
        if (m.mtp.loaded && layer_last == c.n_layers) {   // the MTP layer's own latent cache (cache[n_layers]); its buffers come with spec_init(mtp)
            cache.resize(static_cast<size_t>(ns) + 1, nullptr);
            if (!cu(cudaMalloc(&cache[static_cast<size_t>(ns)], latent_layer_bytes(o.latent, kv0, c.kv_lora, c.rope)), "cudaMalloc (MTP latent cache)", err)) return false;
            kv_cap_l[static_cast<size_t>(ns)] = kv0;
        }
        kv_cap = o.max_ctx;
        for (size_t il = 0; il < cache.size(); ++il) if (cache[il] && kv_cap_l[il] < kv_cap) kv_cap = kv_cap_l[il];
        if (o.age_recent > 0) {   // study: the second (rounded) cache of every MLA layer
            if (o.latent != LatentFmt::F32) { err = "--age-mix needs the fp32 latent cache (the older copy is an emulation)"; return false; }
            cache2.assign(cache.size(), nullptr);
            for (size_t il = 0; il < cache.size(); ++il)
                if (cache[il] && !cu(cudaMalloc(&cache2[il], latent_layer_bytes(o.latent, o.max_ctx, c.kv_lora, c.rope)), "cudaMalloc (older latent cache)", err)) return false;
        }
        // MoE routing capture for the lookahead statistics
        h_ridx.assign(c.n_layers, nullptr);
        h_rw.assign(c.n_layers, nullptr);
        if (o.lookahead) {
            E.stats_.init(c.n_layers);
            for (int r = 0; r < kRing; ++r) {
                if (!cu(cudaEventCreateWithFlags(&snap_ready[r], cudaEventDisableTiming), "event", err) ||
                    !cu(cudaEventCreateWithFlags(&snap_done[r], cudaEventDisableTiming), "event", err))
                    return false;
            }
            if (o.lookahead_k1) {
                d_pred1.assign(c.n_layers, nullptr);
                h_pred1.assign(c.n_layers, nullptr);
                for (int il = c.first_k_dense; il < c.n_layers; ++il)
                    if (!alloc(d_pred1[il], static_cast<size_t>(Nmax) * kLookaheadTopN, err) || !cu(cudaMallocHost(reinterpret_cast<void**>(&h_pred1[il]), static_cast<size_t>(Nmax) * kLookaheadTopN * sizeof(int)), "pinned", err)) return false;
            }
            for (int ki = 0; ki < 2; ++ki) {
                d_pred[ki].assign(c.n_layers, nullptr);
                h_pred[ki].assign(c.n_layers, nullptr);
                pred_ok[ki].assign(c.n_layers, 0);
                la_targets[ki].assign(c.n_layers, {});
                if (!((o.lookahead_ks >> ki) & 1)) continue;   // this predictor is not wanted (the tiers use one: k = 2 for Mode B, k = 4 for Mode C)
                for (int il = c.first_k_dense; il < c.n_layers; ++il) {
                    if (!alloc(d_pred[ki][il], static_cast<size_t>(Nmax) * kLookaheadTopN, err) || !cu(cudaMallocHost(reinterpret_cast<void**>(&h_pred[ki][il]), static_cast<size_t>(Nmax) * kLookaheadTopN * sizeof(int)), "pinned", err))
                        return false;
                    if (hp_dev[ki].empty()) hp_dev[ki].assign(c.n_layers, nullptr);
                    {
                        void* dp = nullptr;
                        hp_dev[ki][il] = cudaHostGetDevicePointer(&dp, h_pred[ki][il], 0) == cudaSuccess && dp ? static_cast<int*>(dp) : nullptr;
                        cudaGetLastError();
                    }
                    la_targets[ki][lookahead_source_layer(il, kLookaheadKs[ki])].push_back(il);
                    if (!m.layers[il].moe.look[ki]) { err = "lookahead is on but the model was loaded without the Section 2 routers"; return false; }
                }
            }
        }
        if (o.lookahead_stats || o.capture)   // the routing capture is only read by the statistics and the capture mode: two small D2H copies per MoE layer are not free
            for (int il = c.first_k_dense; il < c.n_layers; ++il) {
                if (!cu(cudaMallocHost(reinterpret_cast<void**>(&h_ridx[il]), static_cast<size_t>(Nmax) * c.top_k * sizeof(int)), "pinned", err) ||
                    !cu(cudaMallocHost(reinterpret_cast<void**>(&h_rw[il]), static_cast<size_t>(Nmax) * c.top_k * sizeof(float)), "pinned", err))
                    return false;
            }
        reset();
        return true;
    }

    void reset() {
        if (S_pool) cudaMemset(S_pool, 0, S_sz * n_kda * sizeof(float));
        if (hist_pool) cudaMemset(hist_pool, 0, hist_sz * n_kda * sizeof(float));
        if (d_rdelta) cudaMemset(d_rdelta, 0, sizeof(int));
        cudaDeviceSynchronize();
    }

    void zero_cache() {   // L32-LONG: every latent cache zeroed (fake_context)
        for (size_t il = 0; il < cache.size(); ++il) if (cache[il]) cudaMemset(cache[il], 0, latent_layer_bytes(E.opt.latent, kv_cap_l[il], c.kv_lora, c.rope));
        cudaDeviceSynchronize();
    }

    // lazy latent KV: capacity for NEED rows.  Per cache: a new buffer of the doubled size (the pool slots of the tier store are given back when the card has no room), the old rows copied, the old buffer freed.
    // The kernels keep getting max_ctx as their plan bound (the split plan, hence the bits, do not depend on the capacity); they read only rows below the position (+ at most one tile, inside the margin the caller adds).
    bool grow_kv(int need, std::string& err) {
        need = std::min(need, E.opt.max_ctx);
        if (need <= kv_cap) return true;
        // the smallest step that covers the need (at least 25 % more than now, rounded up to 256 rows below 8192, to 4096 above): a prompt span that needs 33000 rows must not take 65536
        int ncap = std::max(need, kv_cap + kv_cap / 4);
        const int unit = ncap < 8192 ? 256 : 4096;
        ncap = (ncap + unit - 1) / unit * unit;
        if (ncap > E.opt.max_ctx - E.opt.max_ctx / 8) ncap = E.opt.max_ctx;   // within an eighth of the maximum: take it all
        ncap = std::min(ncap, E.opt.max_ctx);
        cudaStreamSynchronize(st);
        for (auto& kv : graphs) cudaGraphExecDestroy(kv.second);   // captured steps hold the old cache pointers: captured again at their next use
        graphs.clear();
        const size_t nbytes = latent_layer_bytes(E.opt.latent, ncap, c.kv_lora, c.rope);
        static const bool force_release = [] { const char* f = std::getenv("STRATA_L32_KV_FORCE_RELEASE"); return f && f[0] == '1'; }();   // tests: give one chunk of pool slots back at every growth step even when the card has room
        if (force_release && E.provider_) E.provider_->release_bytes(1);
        for (size_t il = 0; il < cache.size(); ++il) {
            if (!cache[il] || kv_cap_l[il] >= ncap) continue;
            void* nb = nullptr;
            make_room(nbytes);
            cudaError_t e = cudaMalloc(&nb, nbytes);
            for (int t = 0; e != cudaSuccess && E.provider_ && t < 64; ++t) {
                (void)cudaGetLastError();
                if (E.provider_->release_bytes(nbytes) == 0) break;
                e = cudaMalloc(&nb, nbytes);
            }
            if (e != cudaSuccess) {
                (void)cudaGetLastError();
                err = "context needs " + std::to_string(ncap) + " positions of latent cache and the card has no more memory for it (" + cudaGetErrorString(e) + ")";
                kv_cap = E.opt.max_ctx;
                for (size_t j = 0; j < cache.size(); ++j) if (cache[j] && kv_cap_l[j] < kv_cap) kv_cap = kv_cap_l[j];
                return false;
            }
            const size_t old = latent_layer_bytes(E.opt.latent, kv_cap_l[il], c.kv_lora, c.rope);
            cudaMemcpyAsync(nb, cache[il], old, cudaMemcpyDeviceToDevice, st);
            cudaMemsetAsync(static_cast<char*>(nb) + old, 0, nbytes - old, st);
            cudaStreamSynchronize(st);
            cudaFree(cache[il]);
            cache[il] = nb;
            kv_cap_l[il] = ncap;
        }
        kv_cap = E.opt.max_ctx;
        for (size_t j = 0; j < cache.size(); ++j) if (cache[j] && kv_cap_l[j] < kv_cap) kv_cap = kv_cap_l[j];
        std::printf("latent KV cache: %d of %d rows (lazy: grown with the conversation)\n", kv_cap, E.opt.max_ctx);
        return true;
    }

    void destroy() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        if (big_valid) { scr_bind(dec_set); scr_free(big_set); big_valid = false; }   // scratch regrow: the members below are the small set again
        f(mla_ws);
        for (auto*& p : snap) f(p);
        f(x); f(h); f(cur); f(proj); f(qn); f(kn); f(vc); f(ko); f(beta); f(q); f(q_lat); f(q_lat_n); f(ckv); f(qabs); f(ctx); f(av); f(gate); f(g); f(u); f(a); f(rlog); f(rw); f(gu); f(ye); f(logits);
        f(h_prelude); f(loop_states[0]); f(loop_states[1]); f(loop_keys); f(loop_msg_a); f(loop_msg_m); f(loop_cat); f(loop_z); f(loop_gain); f(loop_forget); f(loop_gated);
        f(mla_exp_ws); f(ridx); f(rcnt); f(ecnt); f(kscr); f(ids); f(actp); f(q8[0]); f(q8[1]); f(fa[0]); f(fa[1]); f(S_pool); f(hist_pool); f(S_ck); f(hist_ck); f(la_u); f(la_logits); f(la_f); f(la_q8);
        for (auto*& p : cache) if (p) { cudaFree(p); p = nullptr; }
        for (auto*& p : cache2) if (p) { cudaFree(p); p = nullptr; }
        for (auto e : evp) cudaEventDestroy(e);
        for (auto& kv : graphs) cudaGraphExecDestroy(kv.second);
        graphs.clear();
        gpu::moe_tc_free(tcw);
        spec.destroy();
        f(snapS); f(snapH); f(tv); f(ti); f(d_uniq);
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
        f(d_pos);
        f(d_rdelta); f(mm_emb); f(mm_flag); f(d_mpos);
        f(ysh); f(xs); f(ids_sp); f(pos_arr);
        if (hx_ws) { cudaFree(hx_ws); hx_ws = nullptr; }
        for (auto*& pp : hx_wk) if (pp) { cudaFree(pp); pp = nullptr; }
        for (auto*& pp : hx_wv) if (pp) { cudaFree(pp); pp = nullptr; }
        if (st2) cudaStreamDestroy(st2);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (ev_sh) cudaEventDestroy(ev_sh);
        ev_sh = nullptr;
        st2 = nullptr; ev_fork = ev_join = nullptr;
        if (h_pos) { cudaFreeHost(h_pos); h_pos = nullptr; }
        for (int r = 0; r < kRing; ++r) { f(snap[r]); if (snap_ready[r]) cudaEventDestroy(snap_ready[r]); if (snap_done[r]) cudaEventDestroy(snap_done[r]); }
        for (int ki = 0; ki < 2; ++ki) {
            for (auto*& p : d_pred[ki]) f(p);
            for (auto*& p : h_pred[ki]) if (p) { cudaFreeHost(p); p = nullptr; }
        }
        for (auto*& p : d_pred1) f(p);
        for (auto*& p : h_pred1) if (p) { cudaFreeHost(p); p = nullptr; }
        for (auto*& p : h_ridx) if (p) { cudaFreeHost(p); p = nullptr; }
        for (auto*& p : h_rw) if (p) { cudaFreeHost(p); p = nullptr; }
        if (st) cudaStreamDestroy(st);
        if (la) cudaStreamDestroy(la);
        st = la = nullptr;
    }

    // ---- building blocks
    Act make_act(const float* src, int N, int K, bool fwht, int slot, int q8mode = -1) {
        if (q8mode < 0 ? E.opt.act_q8 : q8mode != 0) {
            gpu::quant_q8(src, q8[slot], N, K, fwht, st);
            return {q8[slot], true};
        }
        if (fwht) {
            gpu::fwht128(src, fa[slot], N, K, st);
            return {fa[slot], false};
        }
        return {src, false};
    }
    void gemv(const DevMat& W, Act ac, int N, float* out, int out_stride, bool acc) {
        if (W.qp && N == 1 && !ac.q8) { gpu::gemv_s8p1(W.qp, W.ep, W.rows, W.cols, static_cast<const float*>(ac.p), out, acc, st); return; }
        gpu::gemv_sk(W.p, W.code, W.rows, W.cols, ac.p, ac.q8, N, out, out_stride, acc, st); }

    void kda_layer(int il, int slot, int N) {
        const Layer& L = m.layers[il];
        const KdaLayer& K = L.kda;
        const int H = c.H, hd = c.hd;
        Act a = make_act(h, N, D, false, 0);
        gemv(K.qkvfg, a, N, proj, 5 * C, false);
        const bool fbeta = N <= 16 && E.opt.fuse_router && E.opt.fuse_kda && !(E.opt.kda_chunked && N > E.opt.kda_seq_max_n) && (hd == 128 || hd == 64);   // the beta logit is computed inside the step kernel
        if (!fbeta) gpu::gemv_f32(K.b_proj, H, D, h, N, beta, st);
        mark(L_KDA_PROJ);
        float *sn = nullptr, *he = nullptr;
        if (snap_active && N > 1) {   // speculative verify: per-token snapshots (the sequential recurrence, the one a single decode step runs)
            const size_t k = static_cast<size_t>(S[slot] - S_pool) / S_sz;
            sn = snapS + k * snap_slots * S_sz;
            he = snapH + k * 3 * C * ext_len;
        }
        if (!(E.opt.kda_chunked && N > E.opt.kda_seq_max_n) && E.opt.fuse_kda) {
            gpu::kda_step_fused(S[slot], proj, 5 * C, K.qconv, K.kconv, K.vconv, hist[slot], beta, K.A_log, K.dt_bias, K.o_norm, c.kda_lower_bound, c.eps, ko, N, H, hd, st, sn, he, ext_len, fbeta ? K.b_proj : nullptr, h, D);
        } else {
            gpu::kda_prep(proj, 5 * C, K.qconv, K.kconv, K.vconv, hist[slot], qn, kn, vc, N, H, hd, st, he, ext_len);
            gpu::kda_step(S[slot], qn, kn, vc, proj + 3 * C, 5 * C, proj + 4 * C, 5 * C, beta, K.A_log, K.dt_bias, K.o_norm, c.kda_lower_bound, c.eps, ko, N, H, hd, E.opt.kda_chunked && N > E.opt.kda_seq_max_n, st, sn, kscr, kscr_floats);
        }
        mark(L_KDA_REC);
        Act o = make_act(ko, N, C, false, 0);
        gemv(K.o, o, N, x, D, true);
        mark(L_KDA_OUT);
    }
    void kda_layer(int il, int N) { kda_layer(il, il, N); }

    void mla_layer(int il, int slot, int N, int pos0) {
        const MlaLayer& M = LY(il).mla;
        const int H = c.H, W = c.mla_latent_vals();
        Act a = make_act(h, N, D, false, 0);
        if (c.q_lora > 0) {
            gemv(M.q_a, a, N, q_lat, c.q_lora, false);
            gpu::rmsnorm(q_lat, M.q_a_ln, c.eps, q_lat_n, N, c.q_lora, st);
            Act aq = make_act(q_lat_n, N, c.q_lora, false, 1);
            gemv(M.q_b, aq, N, q, c.mla_q_dim(), false);
        } else {
            gemv(M.q, a, N, q, c.mla_q_dim(), false);
        }
        gemv(M.kva, a, N, ckv, W, false);
        gpu::gemv_f32(M.g_proj, H, D, h, N, gate, st);
        mark(L_MLA_PROJ);
        gpu::mla_prep(q, ckv, W, M.kva_ln, cache[slot], d_pos, N, H, c.nope, c.rope, c.kv_lora, c.rope_theta, c.eps, E.opt.latent, E.opt.max_ctx, E.opt.age_recent > 0 ? 0 : E.opt.emul_lat, E.opt.age_recent > 0 ? 0 : E.opt.emul_pe, E.opt.rope_fp32, st,
                      mm_mpos_on ? d_mpos : nullptr, d_rdelta);
        if (E.opt.age_recent > 0)
            gpu::mla_prep_old(ckv, W, M.kva_ln, cache2[slot], d_pos, N, c.nope, c.rope, c.kv_lora, c.rope_theta, c.eps, E.opt.max_ctx, E.opt.emul_lat, E.opt.emul_pe, E.opt.rope_fp32, st, mm_mpos_on ? d_mpos : nullptr, d_rdelta);
#if defined(STRATA_USE_HIP)
        if (hx_ws && N > E.opt.kda_seq_max_n && il <= c.n_layers && hx_wk[il] && (E.opt.latent == LatentFmt::F32 || E.opt.latent == LatentFmt::F16X2) && E.opt.age_recent == 0 && !mm_mpos_on) {   // expanded-form WMMA kernel: replaces qabs, the attention kernel and mla_out
            gpu::mla_exph_prefill(q, cache[slot], E.opt.latent == LatentFmt::F16X2 ? 2 * W : W, E.opt.latent == LatentFmt::F16X2 ? 3 : 0, hx_wk[il], hx_wv[il], gate, av, N, H, pos0, 1.0f / std::sqrt(static_cast<float>(c.nope + c.rope)), hx_ws, hx_ws_bytes, E.opt.mla_hipx_slab, st);
            mark(L_MLA_ATT);
            Act o = make_act(av, N, H * c.vhead, false, 0);
            gemv(M.dense, o, N, x, D, true);
            mark(L_MLA_OUT);
            return;
        }
#else
        if (mla_exp_ws && M.wk16 && N > E.opt.kda_seq_max_n && N > E.opt.graph_max_n && N >= E.opt.mla_exp_min_n && E.opt.age_recent == 0 && !mm_mpos_on) {   // the expanded form: replaces qabs, the attention kernel and mla_out
            gpu::mla_exp_prefill(q, static_cast<const float*>(cache[slot]), W, M.wk16, M.wv16, gate, av, N, H, pos0, 1.0f / std::sqrt(static_cast<float>(c.nope + c.rope)), mla_exp_ws, mla_exp_ws_bytes,
                                 E.opt.mla_exp_slab, st);
            mark(L_MLA_ATT);
            Act o = make_act(av, N, H * c.vhead, false, 0);
            gemv(M.dense, o, N, x, D, true);
            mark(L_MLA_OUT);
            return;
        }
#endif
        gpu::mla_qabs(q, M.wk_b, qabs, N, H, c.nope, c.rope, c.kv_lora, st);
        if (E.opt.mla_kernel > 0)
            gpu::mla_attn_fast(qabs, q, cache[slot], d_pos, ctx, N, H, c.nope, c.rope, c.kv_lora, 1.0f / std::sqrt(static_cast<float>(c.nope + c.rope)), E.opt.latent, E.opt.max_ctx,
                               (E.opt.mla_prefill_kernel > 0 && N > E.opt.kda_seq_max_n) ? E.opt.mla_prefill_kernel : E.opt.mla_kernel, mla_ws, mla_ws_bytes, st,
                               E.opt.age_recent > 0 ? cache2[slot] : nullptr, E.opt.age_recent);
        else
            gpu::mla_attn(qabs, q, cache[slot], d_pos, ctx, N, H, c.nope, c.rope, c.kv_lora, 1.0f / std::sqrt(static_cast<float>(c.nope + c.rope)), E.opt.latent == LatentFmt::F32, st);
        mark(L_MLA_ATT);
        gpu::mla_out(ctx, M.wv_b, gate, av, N, H, c.vhead, c.kv_lora, st);
        Act o = make_act(av, N, H * c.vhead, false, 0);
        gemv(M.dense, o, N, x, D, true);
        mark(L_MLA_OUT);
    }
    void mla_layer(int il, int N, int pos0) { mla_layer(il, il, N, pos0); }

    // gate / up / swiglu in one kernel when both are S8_K, the activation is float and the batch is small (decode, verify)
    bool fused_gu(const DevMat& G, const DevMat& U, const Act& ac, int N, float lim, float* outp, int ostride) {
        if (!E.opt.fuse_gu || ac.q8 || G.code != 8 || U.code != 8 || G.rows != U.rows || N > 16 || (E.opt.tc_min_n > 0 && N >= E.opt.tc_min_n)) return false;
        gpu::gemv2_swiglu_s8(G.p, U.p, G.rows, G.cols, static_cast<const float*>(ac.p), N, lim, E.opt.clamp_after_silu, outp, ostride, st);
        return true;
    }

    void dense_ffn(int il, int N) {
        const DenseMlp& F = m.layers[il].dense;
        Act a = make_act(cur, N, D, false, 0);
        if (!fused_gu(F.gate, F.up, a, N, 0.0f, this->a, c.I_dense)) {
            gemv(F.gate, a, N, g, c.I_dense, false);
            gemv(F.up, a, N, u, c.I_dense, false);
            gpu::swiglu(g, c.I_dense, u, c.I_dense, 0.0f, E.opt.clamp_after_silu, this->a, c.I_dense, N, c.I_dense, st);
        }
        Act b = make_act(this->a, N, c.I_dense, false, 0);
        gemv(F.down, b, N, x, D, true);
        mark(L_DENSE);
    }

    void moe_ffn(int il, int N, bool fr = false, bool allow_fuse_next = true) {
        const MoeLayer& M = LY(il).moe;
        const EngineOptions& o = E.opt;
        const bool dual = o.dual_stream && !o.profile;
        const bool grouped = o.tc_moe_min_n > 0 && N >= o.tc_moe_min_n && !o.act_q8 && (!E.provider_ || o.tier_grouped) && !(il >= c.n_layers && m.mtp.min_code < 4 && !mtp_grouped_on());   // the grouped kernels skip a null table entry, so the tiers' passes work with them (o.tier_grouped); not the 2 / 3-bit codes
        const bool low_experts = il >= c.n_layers && m.mtp.min_code < 4;   // the MTP layer with 2 / 3-bit experts (AMD: launches the two extra expert decoders)
        const bool rq8 = o.act_q8 || (o.moe_q8 && !grouped);
        Act ah{};
        if (fr) gpu::router_fused(x, LY(il).post_ln, c.eps, cur, M.gate_w, M.gate_bias, rlog, rcnt, c.topk_group, c.routed_scale, ridx, rw, N, st);   // rmsnorm + gate + routing, one launch
        if (dual) { cudaEventRecord(ev_fork, st); cudaStreamWaitEvent(st2, ev_fork, 0); }
        const cudaStream_t main_st = st;
        // branch A (st2 when dual): the FWHT-128 of the routed experts' input first (the routed GEMMs wait for it), then the shared expert (S8_K on the plain activation, no FWHT)
        auto fwht_part = [&]() { ah = make_act(cur, N, D, true, 1, rq8 ? 1 : 0); };
        auto shared_part = [&]() {
            Act a = make_act(cur, N, D, false, 0);
            if (!fused_gu(M.sh_gate, M.sh_up, a, N, c.shared_limit(il), this->a, c.I_shared)) {
                gemv(M.sh_gate, a, N, g, c.I_shared, false);
                gemv(M.sh_up, a, N, u, c.I_shared, false);
                gpu::swiglu(g, c.I_shared, u, c.I_shared, c.shared_limit(il), o.clamp_after_silu, this->a, c.I_shared, N, c.I_shared, st);
            }
            Act b = make_act(this->a, N, c.I_shared, false, 0);
            gemv(M.sh_down, b, N, dual ? ysh : x, D, !dual);
            mark(L_SHARED);
        };
        if (dual) {
            st = st2;
            fwht_part();
            cudaEventRecord(ev_join, st2);
            shared_part();
            cudaEventRecord(ev_sh, st2);
            st = main_st;
        }
        // branch B (st): router
        if (!fr) {
            gpu::gemv_f32(M.gate_w, c.n_exp, D, cur, N, rlog, st);
            gpu::alflb_route(rlog, nullptr, M.gate_bias, c.n_exp, c.n_group, c.topk_group, c.top_k, c.routed_scale, true, ridx, rw, N, st);
        }
        // opt-in, not exact (--skip-tau / STRATA_L32_SKIP_TAU): drop a decode / verify token's routed experts below tau of its routing weight (the tier store then fetches nothing for them)
        if (o.skip_tau > 0.0f && N <= 16 && il < c.n_layers) gpu::prune_experts(ridx, rw, N, c.top_k, o.skip_tau, st);
        if (uniq_on && N > 1 && il < c.n_layers) gpu::count_unique(ridx, N * c.top_k, c.n_exp, d_uniq + il, st);
        if (il < c.n_layers && h_ridx[il]) {
            cudaMemcpyAsync(h_ridx[il], ridx, static_cast<size_t>(N) * c.top_k * sizeof(int), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_rw[il], rw, static_cast<size_t>(N) * c.top_k * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
        mark(L_ROUTER);
        if (dual) cudaStreamWaitEvent(st, ev_join, 0);
        else {
            // single stream: the store may start the host's planning and the demand copies of this layer while the shared expert runs (it has nothing to do with the routed experts)
            if (E.provider_ && (il < c.n_layers || E.provider_->serves_mtp())) E.provider_->route_begin(il, N, ridx, c.top_k, st);
            shared_part();
            fwht_part();
        }
        // routed experts: FWHT-128 on the input (done above), W_gu, swiglu (clamp where the layer says), / S_xd, FWHT-128, W_dn
        const bool mt = il >= c.n_layers;   // the MTP layer: its experts are resident in the sidecar block, never through the tier store
        const bool mtp_pool = mt && E.provider_ && E.provider_->serves_mtp();   // the sidecar's experts are LRU slots of the tier store (pinned RAM -> card), not a resident block
        const int base = (mt && !mtp_pool) ? 0 : (il - c.first_k_dense) * c.n_exp;   // pooled MTP layer: table index n_gi .. n_gi + E - 1 (il = n_layers)
        const uint8_t* sec4p = mt ? m.mtp.d_sec4 : m.d_sec4;
        const ExpertDesc* edesc = mt ? (mtp_pool ? m.mtp.d_experts - base : m.mtp.d_experts) : m.d_experts;   // the kernels read edesc[base + e] and slab_ptrs[base + e]
        if (E.provider_ && !mt) E.provider_->set_route_buffers(rw, ye);   // the layer router weights and the pair rows of ye (the tiers read / rewrite them: --turbo-ssd)
        const uint8_t* const* slabs = (mt && !mtp_pool) ? m.mtp.d_slab_ptrs : (E.provider_ ? E.provider_->prepare(il, N, ridx, c.top_k, st) : m.d_slab_ptrs);
        if (span_n && span_first && E.provider_ && !mt) E.provider_->layer_hint(il + 1, span_n);   // the staging of this layer is enqueued: the next layer's experts may travel while it computes
        if (!pend.empty() && !mt && E.sink_) flush_predictions();   // prepare() has synchronized the stream: the predictions enqueued before this layer are on the host
        // CPU co-execution of cold misses (tiers): float activations and the plain kernels only
        const bool cpux = !mt && E.provider_ && E.provider_->cpu_pending();
        if (cpux) {
            if (ah.q8 || rq8 || grouped) { std::fprintf(stderr, "strata-ling32: CPU co-execution needs float activations and the plain MoE kernels\n"); std::abort(); }
            E.provider_->cpu_begin(il, N, static_cast<const float*>(ah.p), gu, static_cast<float*>(actp), ye, st);
        }
        // single token, all experts resident, float activations: gate/up + act + down in one kernel
        const bool fused_exp = o.fuse_experts && N == 1 && !grouped && !ah.q8 && !rq8 && (!E.provider_ || (mt && !mtp_pool)) && !cpux && gpu::moe_experts_fused_ok(c.top_k, D, c.I_moe);
        if (fused_exp) {
            gpu::moe_experts_fused(sec4p, edesc, base, ridx, c.top_k, D, c.I_moe, static_cast<const float*>(ah.p), c.routed_limit(il), o.clamp_after_silu, gu, ye, ecnt, slabs, st);
            mark(L_MOE_GU);
        }
        // tiering: a layer whose experts do not all fit the card / ring at once runs in several passes (null table entries are skipped by the kernels)
        // STRATA_L32_MTP_TC_CHECK=1 (measurement only): the grouped tensor-core result of the MTP layer against the per-pair kernels on the same inputs; prints max |diff| / rms of the first calls
        auto tc_report = [&](const char* what, const float* got, const float* ref, size_t n) {
            static int calls = 0;
            if (calls >= 12) return;
            ++calls;
            std::vector<float> a(n), b(n);
            cudaMemcpy(a.data(), got, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ref, n * 4, cudaMemcpyDeviceToHost);
            double e = 0, r = 0;
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) {
                if (a[i] != a[i] || b[i] != b[i]) { ++bad; continue; }
                e = std::fmax(e, std::fabs(double(a[i]) - b[i]));
                r += double(b[i]) * b[i];
            }
            std::fprintf(stderr, "ling32 MTP tc check: %s N=%d n=%zu max|diff|=%.4g rms(ref)=%.4g rel=%.3g nan=%zu\n", what, N, n, e, std::sqrt(r / double(n) + 1e-30), e / std::sqrt(r / double(n) + 1e-30), bad);
        };
        auto tc_check_gu = [&](const uint8_t* s4, const ExpertDesc* ed, int bs, const uint8_t* const* sl, const Act& act, int P, int Nn, const float* got) {
            static float* ref = nullptr;
            static size_t cap = 0;
            const size_t need = size_t(P) * 2 * c.I_moe;
            if (need > cap) { if (ref) cudaFree(ref); cudaMalloc(reinterpret_cast<void**>(&ref), need * 4); cap = need; }
            cudaStreamSynchronize(st);
            gpu::moe_gu(s4, ed, bs, ridx, Nn, c.top_k, c.n_exp, D, c.I_moe, act.p, act.q8, ref, st, sl);
            cudaStreamSynchronize(st);
            tc_report("gate/up", got, ref, need);
        };
        auto tc_check_dn = [&](const uint8_t* s4, const ExpertDesc* ed, int bs, const uint8_t* const* sl, const void* act, int Nn, const float* got) {
            static float* ref = nullptr;
            static size_t cap = 0;
            const size_t need = size_t(Nn) * c.top_k * D;
            if (need > cap) { if (ref) cudaFree(ref); cudaMalloc(reinterpret_cast<void**>(&ref), need * 4); cap = need; }
            cudaStreamSynchronize(st);
            gpu::moe_dn(s4, ed, bs, ridx, Nn, c.top_k, c.n_exp, D, c.I_moe, act, false, ref, st, sl);
            cudaStreamSynchronize(st);
            tc_report("down", got, ref, need);
        };
        const int passes = fused_exp ? 0 : ((E.provider_ && (!mt || mtp_pool)) ? E.provider_->passes() : 1);
        for (int pj = 0; pj < passes; ++pj) {
            if (pj) slabs = E.provider_->next_pass(pj, st);
            if (grouped) {
                const int P = N * c.top_k;
                gpu::moe_tc_route(tcw, ridx, P, st);
                gpu::moe_tc_gu(tcw, sec4p, edesc, base, slabs, P, c.top_k, D, c.I_moe, static_cast<const float*>(ah.p), gu, st, low_experts);
                if (low_experts && pj == 0 && mtp_tc_check()) tc_check_gu(sec4p, edesc, base, slabs, ah, P, N, gu);
            } else {
                gpu::moe_gu(sec4p, edesc, base, ridx, N, c.top_k, c.n_exp, D, c.I_moe, ah.p, ah.q8, gu, st, slabs);
            }
            mark(L_MOE_GU);
            if (cpux && pj == 0) E.provider_->cpu_after_gu(st);
            gpu::moe_act(sec4p, edesc, base, ridx, gu, N, c.top_k, c.I_moe, c.routed_limit(il), o.clamp_after_silu, actp, rq8, st, slabs);
            if (cpux && pj == 0) E.provider_->cpu_after_act(st);
            if (grouped) {
                gpu::moe_tc_dn(tcw, sec4p, edesc, base, slabs, N * c.top_k, c.top_k, D, c.I_moe, static_cast<const float*>(actp), ye, st, low_experts);
                if (low_experts && pj == 0 && mtp_tc_check()) tc_check_dn(sec4p, edesc, base, slabs, actp, N, ye);
            } else gpu::moe_dn(sec4p, edesc, base, ridx, N, c.top_k, c.n_exp, D, c.I_moe, actp, rq8, ye, st, slabs);
        }
        if (cpux) E.provider_->cpu_before_combine(st);
        if (dual) cudaStreamWaitEvent(st, ev_sh, 0);
        if (allow_fuse_next && E.opt.fuse_router && il + 1 < layer_last && D <= 4096) {   // the next layer's input rmsnorm rides on the combine (same numbers)
            gpu::moe_combine_norm(x, ye, rw, N, c.top_k, D, st, dual ? ysh : nullptr, m.layers[il + 1].in_ln, c.eps, h);
            h_ready = true;
        } else {
            gpu::moe_combine(x, ye, rw, N, c.top_k, D, st, dual ? ysh : nullptr);
        }
        mark(L_MOE_DN);
    }

    // Lookahead: the predictions for the layers whose source layer is `s` (the residual entering layer s is x now)
    void lookahead_at(int s, int N) {
        bool any = !la_targets[0][s].empty() || !la_targets[1][s].empty();
        if (!any) return;
        if (la_dbg() & 4) return;
        if (E.sink_ && !E.opt.lookahead_stats && !E.opt.capture && !E.sink_->wants_prediction(N)) return;   // nobody uses the predictions of this forward
        if (E.sink_ && E.provider_ && !E.opt.lookahead_stats && !E.opt.capture && !(la_dbg() & 64) && la_inline()) {
            // The tiers: the predictor runs on the compute stream, right where the residual is, and its result is handed to the store by the compute thread after the next
            // layer router sync (flush_predictions).  No second stream, no snapshot copy, no events and no host callback: on the R9700 the second stream with its events cost
            // 11 ms per decode token (a third of the step) although it did almost nothing.
            for (int ki = 0; ki < 2; ++ki)
                for (int il : la_targets[ki][s]) {
                    const MoeLayer& M = m.layers[il].moe;
                    gpu::rmsnorm(x, nullptr, 1e-6f, la_u, N, D, st);
                    Act ac;
                    if (E.opt.act_q8) { gpu::quant_q8(la_u, la_q8, N, D, false, st); ac = {la_q8, true}; }
                    else ac = {la_u, false};
                    gpu::gemv_sk(M.look[ki].p, M.look[ki].code, M.look[ki].rows, M.look[ki].cols, ac.p, ac.q8, N, la_logits, c.n_exp, false, st);
                    int* dst = (!hp_dev[ki].empty() && hp_dev[ki][il]) ? hp_dev[ki][il] : nullptr;   // the route kernel writes into pinned host memory directly: one op less per layer
                    gpu::alflb_route(la_logits, M.look_bias[ki], M.gate_bias, c.n_exp, c.n_group, E.opt.lookahead_group_mask ? c.topk_group : c.n_group, kLookaheadTopN, c.routed_scale, false, dst ? dst : d_pred[ki][il], nullptr, N, st);
                    if (!dst) cudaMemcpyAsync(h_pred[ki][il], d_pred[ki][il], static_cast<size_t>(N) * kLookaheadTopN * sizeof(int), cudaMemcpyDeviceToHost, st);
                    pend.push_back({il, kLookaheadKs[ki], N, h_pred[ki][il]});
                }
            return;
        }
        const bool timed = la_time_on();
        const auto lt0 = std::chrono::steady_clock::now();
        const int r = ring_next;
        ring_next = (ring_next + 1) % kRing;
        if (snap_used[r]) {
            cudaEventSynchronize(snap_done[r]);
            if (timed) g_la_sync_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - lt0).count();
        }
        if (!(la_dbg() & 16)) cudaMemcpyAsync(snap[r], x, static_cast<size_t>(N) * D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (!(la_dbg() & 16)) cudaEventRecord(snap_ready[r], st);
        if (!(la_dbg() & 16)) cudaStreamWaitEvent(la, snap_ready[r], 0);
        for (int ki = 0; ki < 2; ++ki)
            for (int il : la_targets[ki][s]) {
                const MoeLayer& M = m.layers[il].moe;
                if (!(la_dbg() & 2)) gpu::rmsnorm(snap[r], nullptr, 1e-6f, la_u, N, D, la);
                Act ac;
                if (la_dbg() & 2) ac = {la_u, false}; else if (E.opt.act_q8) { gpu::quant_q8(la_u, la_q8, N, D, false, la); ac = {la_q8, true}; }
                else ac = {la_u, false};
                if (!(la_dbg() & 2)) gpu::gemv_sk(M.look[ki].p, M.look[ki].code, M.look[ki].rows, M.look[ki].cols, ac.p, ac.q8, N, la_logits, c.n_exp, false, la);
                if (!(la_dbg() & 2)) gpu::alflb_route(la_logits, M.look_bias[ki], M.gate_bias, c.n_exp, c.n_group, E.opt.lookahead_group_mask ? c.topk_group : c.n_group, kLookaheadTopN, c.routed_scale, false, d_pred[ki][il], nullptr, N, la);
                if (!(la_dbg() & 32)) cudaMemcpyAsync(h_pred[ki][il], d_pred[ki][il], static_cast<size_t>(N) * kLookaheadTopN * sizeof(int), cudaMemcpyDeviceToHost, la);
                pred_ok[ki][il] = 1;
                if (E.sink_ && !(la_dbg() & 1)) {
                    cbs.push_back(std::unique_ptr<CbCtx>(new CbCtx{E.sink_, il, kLookaheadKs[ki], N, h_pred[ki][il]}));
                    cudaLaunchHostFunc(la, la_callback, cbs.back().get());
                }
            }
        cudaEventRecord(snap_done[r], la);
        snap_used[r] = true;
        if (timed) { g_la_cpu_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - lt0).count(); ++g_la_calls; }
    }

    void loop_control(const LoopLayer& lw, int site, const float* msg, const float* ln_w, float* norm_out, int N) {
        gpu::loop_gate_prep(x, msg, loop_cat, N, D, st);
        gpu::gemv_f32(lw.ctrl_down[site], c.loop_gate_rank, 2 * D, loop_cat, N, loop_z, st);
        gpu::gemv_f32(lw.ctrl_gain[site], D, c.loop_gate_rank, loop_z, N, loop_gain, st);
        gpu::gemv_f32(lw.ctrl_forget[site], D, c.loop_gate_rank, loop_z, N, loop_forget, st);
        gpu::loop_gate_apply(x, msg, loop_gain, loop_forget, loop_gated, N * D, st);
        gpu::rmsnorm(loop_gated, ln_w, c.eps, norm_out, N, D, st);
    }

    // the whole step after the ids are on the device: embedding, layers (plain or looped), final norm, lm_head
    void enqueue_body(int N, int n_logits, int pos0) {
        h_ready = false;
        mark(L_EMBED);
        if (has_embed) gpu::embed_s8k(m.embed.p, c.D, ids, N, x, st);
        if (has_embed && mm_embed_on) gpu::embed_override(x, mm_emb, mm_flag, N, c.D, st);
        mark(L_EMBED);
        if (!c.is_looped()) {
            for (int il = layer_first; il < layer_last; ++il) {
                if (E.opt.capture) capture_in(il, N);
                layer(il, N, pos0);
                if (E.opt.capture) capture_out(il, N);
            }
        } else {
            const size_t nd_bytes = static_cast<size_t>(N) * D * sizeof(float);
            int step = 0;
            auto run_plain = [&](int il, int slot) {
                if (E.opt.capture) capture_in(step, N);
                const Layer& L = LY(il);
                gpu::rmsnorm(x, L.in_ln, c.eps, h, N, D, st);
                if (L.is_mla) mla_layer(il, slot, N, pos0); else kda_layer(il, slot, N);
                const bool fr = L.is_moe && N <= 16 && E.opt.fuse_router && gpu::router_fused_ok(D, c.n_exp, c.n_group, c.top_k, c.topk_group);
                if (!fr) gpu::rmsnorm(x, L.post_ln, c.eps, cur, N, D, st);
                if (L.is_moe) moe_ffn(il, N, fr, false); else dense_ffn(il, N);
                h_ready = false;
                if (E.opt.capture) capture_out_step(step, il, N);
                ++step;
            };
            // Prelude
            for (int il = 0; il < c.loop_start; ++il) run_plain(il, il);
            cudaMemcpyAsync(h_prelude, x, nd_bytes, cudaMemcpyDeviceToDevice, st);
            // Core passes
            const int core_len = c.loop_core_len();
            int prev_buf = 0, cur_buf = 0;
            for (int p = 0; p < c.loop_passes; ++p) {
                if (p > 0) {
                    gpu::loop_rms_stack(loop_states[prev_buf], loop_keys, core_len * N, D, st);
                    cudaMemcpyAsync(x, h_prelude, nd_bytes, cudaMemcpyDeviceToDevice, st);
                }
                for (int ci = 0; ci < core_len; ++ci) {
                    const int il = c.loop_start + ci;
                    const int slot = (p == 0) ? il : (c.n_layers + (p - 1) * core_len + ci);
                    if (p == 0) {
                        run_plain(il, slot);
                    } else {
                        if (E.opt.capture) capture_in(step, N);
                        const Layer& L = LY(il);
                        const LoopLayer& lw = m.loop_layers[static_cast<size_t>(ci)];
                        gpu::loop_depth_read(loop_states[prev_buf], loop_keys, lw.msg_query, loop_msg_a, loop_msg_m, core_len, N, D, st);
                        loop_control(lw, 0, loop_msg_a, L.in_ln, h, N);
                        if (L.is_mla) mla_layer(il, slot, N, pos0); else kda_layer(il, slot, N);
                        loop_control(lw, 1, loop_msg_m, L.post_ln, cur, N);
                        if (L.is_moe) moe_ffn(il, N, false, false); else dense_ffn(il, N);
                        h_ready = false;
                        if (E.opt.capture) capture_out_step(step, il, N);
                        ++step;
                    }
                    if (p + 1 < c.loop_passes)
                        cudaMemcpyAsync(loop_states[cur_buf] + static_cast<size_t>(ci) * N * D, x, nd_bytes, cudaMemcpyDeviceToDevice, st);
                }
                if (p + 1 < c.loop_passes) { prev_buf = cur_buf; cur_buf ^= 1; }
            }
            // Coda
            for (int il = c.loop_end; il < c.n_layers; ++il) run_plain(il, il);
        }
        if (has_head && n_logits > 0) {
            float* xl = x + static_cast<size_t>(N - n_logits) * c.D;
            gpu::rmsnorm(xl, m.final_norm, c.eps, h, n_logits, c.D, st);
            Act a;
            if (E.opt.head_q8) { gpu::quant_q8(h, q8[0], n_logits, c.D, false, st); a = {q8[0], true}; } else a = {h, false};
            if (m.head.qp && n_logits == 1 && !a.q8) gpu::gemv_s8p1(m.head.qp, m.head.ep, m.head.rows, m.head.cols, static_cast<const float*>(a.p), logits, false, st);
            else gpu::gemv_sk(m.head.p, m.head.code, m.head.rows, m.head.cols, a.p, a.q8, n_logits, logits, c.V, false, st);
        }
        mark(L_HEAD);
    }

    // k = 1 (L32-TIER): predict this layer's experts from the residual that ENTERS the layer, with the layer's own router (post-attention norm weights): one attention / KDA block of lead.
    // Section 2 has no k = 1 predictor, so this ignores the attention output of the layer: an approximation whose coverage is measured, not assumed.
    void k1_at(int il, int N) {
        if (d_pred1.empty() || !d_pred1[il] || !E.sink_) return;
        const Layer& L = m.layers[il];
        const MoeLayer& M = L.moe;
        const int r = ring_next;
        ring_next = (ring_next + 1) % kRing;
        if (snap_used[r]) cudaEventSynchronize(snap_done[r]);
        cudaMemcpyAsync(snap[r], x, static_cast<size_t>(N) * D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaEventRecord(snap_ready[r], st);
        cudaStreamWaitEvent(la, snap_ready[r], 0);
        gpu::rmsnorm(snap[r], L.post_ln, c.eps, la_u, N, D, la);
        gpu::gemv_f32(M.gate_w, c.n_exp, D, la_u, N, la_logits, la);
        gpu::alflb_route(la_logits, nullptr, M.gate_bias, c.n_exp, c.n_group, E.opt.lookahead_group_mask ? c.topk_group : c.n_group, kLookaheadTopN, c.routed_scale, false, d_pred1[il], nullptr, N, la);
        cudaMemcpyAsync(h_pred1[il], d_pred1[il], static_cast<size_t>(N) * kLookaheadTopN * sizeof(int), cudaMemcpyDeviceToHost, la);
        cbs.push_back(std::unique_ptr<CbCtx>(new CbCtx{E.sink_, il, 1, N, h_pred1[il]}));
        cudaLaunchHostFunc(la, la_callback, cbs.back().get());
        cudaEventRecord(snap_done[r], la);
        snap_used[r] = true;
    }

    void layer(int il, int N, int pos0) {
        const Layer& L = LY(il);
        if (E.opt.lookahead && la_enabled && il < c.n_layers) lookahead_at(il, N);
        if (E.opt.lookahead_k1 && la_enabled && L.is_moe && il < c.n_layers) k1_at(il, N);
        if (!h_ready) gpu::rmsnorm(x, L.in_ln, c.eps, h, N, D, st);
        h_ready = false;
        if (L.is_mla) mla_layer(il, N, pos0); else kda_layer(il, N);
        const bool fr = L.is_moe && N <= 16 && E.opt.fuse_router && gpu::router_fused_ok(D, c.n_exp, c.n_group, c.top_k, c.topk_group);   // decode: post_ln rmsnorm + gate + routing in one kernel
        if (!fr) gpu::rmsnorm(x, L.post_ln, c.eps, cur, N, D, st);
        if (L.is_moe) moe_ffn(il, N, fr); else dense_ffn(il, N);
    }

    // ---- layer-major prefill of a whole prompt span (L32-PREFILL): the residual of every token of the span lives in xs; layer il runs over all sub-chunks before layer il + 1 starts
    float* xs = nullptr;               // [span rows][D]
    int* ids_sp = nullptr;             // [span rows]
    int* pos_arr = nullptr;            // d_pos of every sub-chunk
    size_t xs_rows = 0, pos_cap = 0;
    int span_n = 0;                    // > 0 while run_span runs: the tokens of the span (the provider's layer hint, no lookahead)
    bool span_first = false;           // the sub-chunk being run is the first of its layer
    bool span_alloc(size_t rows, size_t nsub, std::string& err) {
        if (rows > xs_rows) {
            if (xs) cudaFree(xs);
            if (ids_sp) cudaFree(ids_sp);
            xs = nullptr; ids_sp = nullptr; xs_rows = 0;
            if (!alloc(xs, rows * D, err) || !alloc(ids_sp, rows, err)) return false;
            xs_rows = rows;
        }
        if (nsub > pos_cap) {
            if (pos_arr) cudaFree(pos_arr);
            pos_arr = nullptr; pos_cap = 0;
            if (!alloc(pos_arr, nsub, err)) return false;
            pos_cap = nsub;
        }
        return true;
    }
    bool run_span(const int* hids, int N, int n_logits, int pos0, std::string& err) {
        const int sub = Nmax, ns = (N + sub - 1) / sub;
        if (!span_alloc(static_cast<size_t>(N), static_cast<size_t>(ns), err)) return false;
        std::vector<int> hp(static_cast<size_t>(ns));
        for (int s = 0; s < ns; ++s) hp[static_cast<size_t>(s)] = pos0 + s * sub;
        if (!cu(cudaMemcpy(pos_arr, hp.data(), hp.size() * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy", err) ||
            !cu(cudaMemcpy(ids_sp, hids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy", err))
            return false;
        float* const x_save = x;
        int* const dpos_save = d_pos;
        span_n = N;
        h_ready = false;
        mark(L_EMBED);
        for (int s = 0; s < ns; ++s) {
            const int t0 = s * sub, n = std::min(sub, N - t0);
            if (has_embed) gpu::embed_s8k(m.embed.p, c.D, ids_sp + t0, n, xs + static_cast<size_t>(t0) * D, st);
        }
        mark(L_EMBED);
        for (int il = layer_first; il < layer_last; ++il) {
            if (E.provider_ && c.is_moe(il)) E.provider_->layer_hint(il, N, true);   // the experts of the layer that starts now: its attention / KDA part runs while they travel
            for (int s = 0; s < ns; ++s) {
                const int t0 = s * sub, n = std::min(sub, N - t0);
                x = xs + static_cast<size_t>(t0) * D;
                d_pos = pos_arr + s;
                span_first = s == 0;
                h_ready = false;
                layer(il, n, pos0 + t0);
                h_ready = false;
            }
        }
        x = x_save;
        d_pos = dpos_save;
        span_n = 0;
        span_first = false;
        if (has_head && n_logits > 0) {
            float* xl = xs + static_cast<size_t>(N - n_logits) * D;
            gpu::rmsnorm(xl, m.final_norm, c.eps, h, n_logits, c.D, st);
            Act a;
            if (E.opt.head_q8) { gpu::quant_q8(h, q8[0], n_logits, c.D, false, st); a = {q8[0], true}; } else a = {h, false};
            if (m.head.qp && n_logits == 1 && !a.q8) gpu::gemv_s8p1(m.head.qp, m.head.ep, m.head.rows, m.head.cols, static_cast<const float*>(a.p), logits, false, st);
            else gpu::gemv_sk(m.head.p, m.head.code, m.head.rows, m.head.cols, a.p, a.q8, n_logits, logits, c.V, false, st);
        }
        mark(L_HEAD);
        return true;
    }

    void capture_in(int il, int N) {
        auto& cp = E.cap_[il];
        cp.x_in.resize(static_cast<size_t>(N) * D);
        cudaMemcpyAsync(cp.x_in.data(), x, cp.x_in.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
    }
    void capture_out_step(int step, int il, int N) {
        auto& cp = E.cap_[static_cast<size_t>(step)];
        cp.x_out.resize(static_cast<size_t>(N) * D);
        cudaMemcpyAsync(cp.x_out.data(), x, cp.x_out.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (m.layers[il].is_moe && h_ridx[il]) {
            cp.route_idx.assign(h_ridx[il], h_ridx[il] + static_cast<size_t>(N) * c.top_k);
            cp.route_w.assign(h_rw[il], h_rw[il] + static_cast<size_t>(N) * c.top_k);
        }
    }
    void capture_out(int il, int N) { capture_out_step(il, il, N); }

    void finish_lookahead(int N) {
        cudaStreamSynchronize(la);
        for (int il = c.first_k_dense; il < c.n_layers; ++il)
            for (int ki = 0; ki < 2; ++ki) {
                if (!pred_ok[ki][il]) continue;
                pred_ok[ki][il] = 0;
                if (E.opt.lookahead_stats) E.stats_.add(il, kLookaheadKs[ki], h_ridx[il], h_rw[il], c.top_k, h_pred[ki][il], kLookaheadTopN, N, c.n_exp);
                if (E.opt.capture) E.cap_[il].pred[ki].assign(h_pred[ki][il], h_pred[ki][il] + static_cast<size_t>(N) * kLookaheadTopN);
            }
    }
};

// The stages of one engine, in layer order.  One stage (all layers on `opt.device`) today; the entry points below loop over the list.
struct Ling32Engine::Impl {
    std::vector<std::unique_ptr<StageCtx>> stages;
    StageCtx& stage_of(int il) {
        for (auto& s : stages)
            if (il >= s->layer_first && il < s->layer_last) return *s;
        return *stages.front();
    }
};

bool Ling32Engine::init(GpuModel& model, const EngineOptions& o, std::string& err) {
    destroy();
    opt = o;
#if defined(STRATA_USE_SYCL)
    {   // Intel GPU (SYCL / Level Zero): what the SYCL kernel layer (src/ling32/sycl/) does not have yet is switched off here, loudly where the user asked for it
        auto off = [](bool& f, const char* what) { if (f) { std::fprintf(stderr, "ling32: %s is not available on SYCL yet, ignored\n", what); f = false; } };
        off(opt.cuda_graph, "--graph");
        off(opt.pdl, "--pdl");
        if (opt.mla_expanded && !gpu::mla_exp_ok(128, 64, 128, 512)) off(opt.mla_expanded, "--mla-prefill expanded (needs the XMX engines)");   // the joint_matrix kernel of sycl/ling32_sy_k_mla_exp.cpp
        off(opt.fuse_experts, "--fuse-experts");
        // --tc (the trunk GEMMs of prefill chunks, sycl/ling32_sy_k_moe_xmx.cpp trunk_xmx_try) and --tc-moe (grouped experts) stay: XMX tiles where the device has them, else the float kernels.
        // STRATA_L32_TRUNK_XMX=0 keeps the scalar GEMV for the trunk (A/B).
        if (opt.mla_kernel > 0 || opt.mla_prefill_kernel > 0) { std::fprintf(stderr, "ling32: --mla-kernel is not available on SYCL yet, using the original MLA kernel\n"); opt.mla_kernel = 0; opt.mla_prefill_kernel = 0; }
        opt.fuse_router = false;   // router_fused_ok() decides per shape; the unfused kernels first
    }
#endif
#if defined(STRATA_USE_HIP)
    {   // the tensor-core kernels are wave32 WMMA (RDNA3 / 3.5 / 4: gfx11xx, gfx12xx); other AMD targets keep the dp4a / float kernels
        hipDeviceProp_t prop;
        const bool wmma = hipGetDeviceProperties(&prop, o.device) == hipSuccess && (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 || std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
        if (!wmma && (o.tc_min_n > 0 || o.tc_moe_min_n > 0)) {
            std::fprintf(stderr, "ling32: --tc / --tc-moe need WMMA (gfx11 / gfx12); %s has none, using the float kernels\n", prop.gcnArchName);
            opt.tc_min_n = 0;
            opt.tc_moe_min_n = 0;
        }
        // gfx12 (RDNA4): wider token tiles for the WMMA kernels, bit-identical to the narrow ones (a pair / token never shares an accumulator with another): 64 tokens per block of the trunk GEMM and
        // 32 pairs per tile of the routed experts (an expert slab / weight fragment is decoded half as often).  +20 % prefill on the R9700.  gfx11 (16-half fragments) keeps the narrow tiles; the env switches win.
        if (wmma && std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) {
            if (gpu::g_w2_nt == 0) gpu::g_w2_nt = 4;     // 0 = not set by the env or a config part
            if (gpu::g_w2_etn == 0) gpu::g_w2_etn = 2;
            if (gpu::g_w2_pack < 0) gpu::g_w2_pack = 1;   // the packed trunk GEMM (bit-identical, +12 % prompt reading at 4K on the R9700); STRATA_L32_W2_PACK=0 / config part pack0 turns it off
        } else {
            gpu::g_w2_pack = 0;   // the packed kernel is written for the 8-half fragments of gfx12 only (gfx11 / Strix keep the unpacked kernel)
        }
    }
#endif
    gpu::g_tc_min_n = opt.tc_min_n;
    gpu::g_tc_mode = o.tc_mode;
    m_ = &model;
    p_ = new Impl;
    p_->stages.emplace_back(new StageCtx(*this, model, o.device, 0, model.cfg.n_layers));
    for (auto& sp : p_->stages)
        if (!sp->init(err)) return false;
#if !defined(STRATA_USE_HIP)
    {
        gpu::DeviceGuard dg(o.device);
        int ccmaj = 0;
        cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, o.device);
        gpu::g_pdl_on = opt.pdl && ccmaj >= 9;
    }
    if (opt.mla_expanded) {   // fp16 x 256 copies of wk_b / wv_b for the expanded-form MLA prefill
        gpu::DeviceGuard dg(o.device);
        if (!model.build_mla_expanded(err)) return false;
    }
    if (opt.s8_packed) {   // packed S8_K copies for single-token decode, if 2 GiB stay free after them
        gpu::DeviceGuard dg(o.device);
        if (!model.build_packed_s8(2ull << 30, err)) return false;
    }
#endif
#if defined(STRATA_USE_HIP)
    if (opt.tc_min_n > 0 || opt.tc_moe_min_n > 0)
        for (auto& sp : p_->stages) { gpu::w2_reserve(sp->st); gpu::w2_reserve(sp->st2); }   // the WMMA paths split the activations in scratch memory; a graph capture must not allocate it
#endif
    cap_.assign(static_cast<size_t>(model.cfg.n_slots()), LayerCapture{});
    pos_ = ckpt_pos_ = 0;
    return true;
}

void Ling32Engine::destroy() {
    if (p_) {
        for (auto& sp : p_->stages) {
            gpu::DeviceGuard dg(sp->device);
            sp->destroy();
        }
        delete p_;
        p_ = nullptr;
    }
}

// Decode-cost studies at a context nobody wants to prefill (256K on a 100 tok/s prefill box): an empty KDA state, all-zero latent caches and the position set to n.  The attention reads
// the same bytes and runs the same kernels as at a real position n; the values are zeros (uniform softmax), so this measures cost, never quality.
bool Ling32Engine::ensure_kv(int rows, std::string& err) {
    if (!p_) return true;
    for (auto& sp : p_->stages) {
        gpu::DeviceGuard dg(sp->device);
        if (!sp->grow_kv(rows, err)) return false;
    }
    return true;
}

void Ling32Engine::fake_context(int n) {
    reset();
    { std::string e; ensure_kv(n + kKvMargin, e); }
    if (p_)
        for (auto& sp : p_->stages) {
            gpu::DeviceGuard dg(sp->device);
            sp->zero_cache();
        }
    pos_ = ckpt_pos_ = n;
}

void Ling32Engine::reset() {
    pos_ = ckpt_pos_ = 0;
    rope_delta_ = 0;
    if (p_)
        for (auto& sp : p_->stages) {
            gpu::DeviceGuard dg(sp->device);
            sp->reset();
        }
}

bool Ling32Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err) { return forward_mm(ids, N, n_logits, logits, MmChunk{}, err); }

void Ling32Engine::set_rope_delta(int delta) {
    rope_delta_ = delta;
    if (p_)
        for (auto& sp : p_->stages) {
            gpu::DeviceGuard dg(sp->device);
            sp->set_rdelta(delta);
        }
}

bool Ling32Engine::forward_mm(const int* ids, int N, int n_logits, std::vector<float>* logits, const MmChunk& mm, std::string& err) {
    StageCtx& I = *p_->stages.front();   // one stage today: with several, the loop over stages (embedding on the first, hand-off of x at every border, head on the last) goes here
    gpu::DeviceGuard dg(I.device);
    const Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "context full: position " + std::to_string(pos_ + N) + " > max_ctx " + std::to_string(opt.max_ctx); return false; }
    if (pos_ + N + kKvMargin > I.kv_cap && !I.grow_kv(pos_ + N + kKvMargin, err)) return false;   // lazy latent KV
    if (I.regrow_on) {   // scratch regrow: a prefill-sized forward needs the big scratch set, a decode-sized one gives it back to the pool (not while a speculative request is active: its cycles keep the sets)
        if (N > I.rows_cur) { if (!I.ensure_rows(N, err)) return false; }
        else if (N <= opt.decode_rows && I.big_valid && !(spec_on_ && !plain_on_)) I.trim_scratch();
    }
    if (n_logits > N) n_logits = N;
    if (n_logits > I.lrows) { err = "forward: " + std::to_string(n_logits) + " logits rows asked for, the buffer holds " + std::to_string(I.lrows) + " (EngineOptions::logits_rows)"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    if (provider_) provider_->begin_forward(N);
    I.la_enabled = true;
    I.pend.clear();
    (void)cudaGetLastError();   // HIP has one sticky last-error for all calls: drop what an earlier handled failure (a refused attribute, a not-ready query) left, the checks below look at launches only
    I.set_pos(pos_);
    cudaMemcpyAsync(I.ids, ids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, I.st);
    const bool mm_on = mm.embeds != nullptr || mm.mpos != nullptr;
    I.mm_embed_on = I.mm_mpos_on = false;
    if (mm_on) {
        if (!I.mm_alloc(err)) return false;
        if (mm.embeds) {
            if (!mm.is_embed) { err = "forward_mm: embeds without is_embed"; return false; }
            cudaMemcpyAsync(I.mm_emb, mm.embeds, static_cast<size_t>(N) * c.D * sizeof(float), cudaMemcpyHostToDevice, I.st);
            cudaMemcpyAsync(I.mm_flag, mm.is_embed, static_cast<size_t>(N), cudaMemcpyHostToDevice, I.st);
            I.mm_embed_on = true;
        }
        if (mm.mpos) {
            cudaMemcpyAsync(I.d_mpos, mm.mpos, static_cast<size_t>(N) * 3 * sizeof(int), cudaMemcpyHostToDevice, I.st);
            I.mm_mpos_on = true;
        }
    }
    I.nev = 0;
    const bool use_graph = opt.cuda_graph && N <= opt.graph_max_n && !opt.lookahead && !opt.capture && !opt.profile && !provider_ && !mm_on;
    if (use_graph) {
        const long long key = static_cast<long long>(N) * (1LL << 20) + n_logits;
        auto it = I.graphs.find(key);
        if (it == I.graphs.end() && I.graph_seen.count(key)) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            if (cudaStreamBeginCapture(I.st, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                I.enqueue_body(N, n_logits, pos_);
                if (cudaStreamEndCapture(I.st, &g) == cudaSuccess && g && cudaGraphInstantiate(&ex, g, 0ULL) == cudaSuccess) it = I.graphs.emplace(key, ex).first;
                if (g) cudaGraphDestroy(g);
            }
            cudaGetLastError();
        }
        if (it != I.graphs.end()) {
            cudaGraphLaunch(it->second, I.st);
        } else {
            I.graph_seen.insert(key);
            I.enqueue_body(N, n_logits, pos_);
        }
    } else {
        I.enqueue_body(N, n_logits, pos_);
    }
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        cudaMemcpyAsync(logits->data(), I.logits, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, I.st);
    }
    if (spec_on_ && I.mtp_on && I.upd_hook) I.mtp_prefill_rows(ids, N, pos_);   // prefill under MTP drafting: the MTP layer's cache rows of this chunk (needs the pre-norm residual x, still intact)
    cudaError_t e = cudaStreamSynchronize(I.st);
    I.prof_collect(N);
    if (e != cudaSuccess) { err = std::string("forward: ") + cudaGetErrorString(e); return false; }
    e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("forward: ") + cudaGetErrorString(e); return false; }
    I.la_enabled = false;
    I.mm_embed_on = I.mm_mpos_on = false;
    if (opt.lookahead && !(la_dbg() & 8)) I.finish_lookahead(N);
    if (provider_) provider_->end_forward();
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Ling32Engine::forward_span(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err) {
    if (N < 1) { err = "forward_span: N must be >= 1"; return false; }
    if (n_logits > N) n_logits = N;
    if (n_logits > p_->stages.front()->lrows_full) { err = "forward_span: " + std::to_string(n_logits) + " logits rows asked for, the buffer holds " + std::to_string(p_->stages.front()->lrows_full) + " (EngineOptions::logits_rows)"; return false; }
    const int sub = opt.max_tokens;
    const bool carry = !m_->cfg.is_looped() && (!spec_on_ || span_spec_) && !opt.capture && n_logits <= sub && (N > sub || (provider_ && N >= 128));   // one chunk with a tier store also runs layer-major: the next-layer hint then applies
    if (!carry) {   // the chunk loop of the caller
        for (int t0 = 0; t0 < N; t0 += sub) {
            const int n = std::min(sub, N - t0);
            const bool last = t0 + n >= N;
            if (last && n_logits > n) { err = "forward_span: the last chunk is shorter than n_logits"; return false; }
            if (!forward(ids + t0, n, last ? n_logits : 0, last ? logits : nullptr, err)) return false;
        }
        return true;
    }
    StageCtx& I = *p_->stages.front();
    gpu::DeviceGuard dg(I.device);
    const Cfg& c = m_->cfg;
    if (pos_ + N > opt.max_ctx) { err = "context full: position " + std::to_string(pos_ + N) + " > max_ctx " + std::to_string(opt.max_ctx); return false; }
    if (pos_ + N + kKvMargin > I.kv_cap && !I.grow_kv(pos_ + N + kKvMargin, err)) return false;   // lazy latent KV
    if (I.regrow_on && std::min(N, sub) > I.rows_cur && !I.ensure_rows(std::min(N, sub), err)) return false;   // scratch regrow: the sub-chunks of the span need the big set
    const auto t0c = std::chrono::steady_clock::now();
    if (provider_) provider_->begin_forward(N);
    I.la_enabled = false;   // no lookahead predictions in a span: they are made per sub-chunk for later layers of the same sub-chunk, and the span runs layer-major
    (void)cudaGetLastError();
    I.mm_embed_on = I.mm_mpos_on = false;
    I.nev = 0;
    if (!I.run_span(ids, N, n_logits, pos_, err)) return false;
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        cudaMemcpyAsync(logits->data(), I.logits, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, I.st);
    }
    if (spec_on_ && span_spec_ && I.mtp_on && I.upd_hook) I.mtp_span_rows(ids, N, pos_, span_next_tok_);   // MTP drafting: the cache rows of the span, from its final residual rows
    cudaError_t e = cudaStreamSynchronize(I.st);
    I.prof_collect(N);
    if (e != cudaSuccess) { err = std::string("forward_span: ") + cudaGetErrorString(e); return false; }
    e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("forward_span: ") + cudaGetErrorString(e); return false; }
    if (provider_) provider_->end_forward();
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0c).count();
    return true;
}

bool Ling32Engine::run_layer(int il, const float* x_in, int N, std::vector<float>& x_out, std::string& err, int pos0) {
    StageCtx& I = p_->stage_of(il);
    gpu::DeviceGuard dg(I.device);
    const Cfg& c = m_->cfg;
    if (I.regrow_on && N > I.rows_cur && !I.ensure_rows(N, err)) return false;
    I.set_pos(pos0);
    cudaMemcpyAsync(I.x, x_in, static_cast<size_t>(N) * c.D * 4, cudaMemcpyHostToDevice, I.st);
    I.h_ready = false;   // a single layer on its own input: no pending input norm of a previous layer
    I.layer(il, N, pos0);
    I.h_ready = false;
    x_out.resize(static_cast<size_t>(N) * c.D);
    cudaMemcpyAsync(x_out.data(), I.x, x_out.size() * 4, cudaMemcpyDeviceToHost, I.st);
    const cudaError_t e = cudaStreamSynchronize(I.st);
    if (e != cudaSuccess) { err = std::string("run_layer: ") + cudaGetErrorString(e); return false; }
    if (m_->layers[il].is_moe && I.h_ridx[il]) {
        auto& cp = cap_[il];
        cp.route_idx.assign(I.h_ridx[il], I.h_ridx[il] + static_cast<size_t>(N) * c.top_k);
        cp.route_w.assign(I.h_rw[il], I.h_rw[il] + static_cast<size_t>(N) * c.top_k);
    }
    return true;
}

std::string Ling32Engine::profile_report(bool reset) {
    StageCtx& I = *p_->stages.front();
    if (!opt.profile || I.n_fwd == 0) return "profiling is off or no forward ran\n";
    double tot = 0;
    for (int i = 0; i < StageCtx::L_N; ++i) tot += I.acc[i];
    std::string out;
    char b[200];
    std::snprintf(b, sizeof b, "profile: %ld forward calls, %ld tokens, %.1f ms GPU in sections (%.2f ms / call, %.3f ms / token)\n", I.n_fwd, I.n_tok, tot, tot / I.n_fwd, tot / std::max<long>(1, I.n_tok));
    out += b;
    for (int i = 0; i < StageCtx::L_N; ++i) {
        std::snprintf(b, sizeof b, "  %-28s %9.1f ms  %5.1f %%  %8.3f ms / token\n", StageCtx::kLabName[i], I.acc[i], tot > 0 ? 100.0 * I.acc[i] / tot : 0.0, I.acc[i] / std::max<long>(1, I.n_tok));
        out += b;
    }
    if (reset) { for (double& a : I.acc) a = 0; I.n_fwd = 0; I.n_tok = 0; }
    return out;
}

void Ling32Engine::checkpoint() {
    for (auto& sp : p_->stages) {
        StageCtx& I = *sp;
        gpu::DeviceGuard dg(I.device);
        if (!I.S_ck) {
            cudaMalloc(reinterpret_cast<void**>(&I.S_ck), I.S_sz * I.n_kda * sizeof(float));
            cudaMalloc(reinterpret_cast<void**>(&I.hist_ck), I.hist_sz * I.n_kda * sizeof(float));
        }
        cudaMemcpyAsync(I.S_ck, I.S_pool, I.S_sz * I.n_kda * sizeof(float), cudaMemcpyDeviceToDevice, I.st);
        cudaMemcpyAsync(I.hist_ck, I.hist_pool, I.hist_sz * I.n_kda * sizeof(float), cudaMemcpyDeviceToDevice, I.st);
        cudaStreamSynchronize(I.st);
    }
    ckpt_pos_ = pos_;
}

// ================================================================================================ speculative decoding (MTP drafting)
void Ling32Engine::spec_diag(bool on) {
    StageCtx& I = *p_->stages.front();
    if (on && !I.d_uniq) { cudaMalloc(reinterpret_cast<void**>(&I.d_uniq), static_cast<size_t>(m_->cfg.n_layers) * sizeof(int)); }
    if (I.d_uniq) cudaMemset(I.d_uniq, 0, static_cast<size_t>(m_->cfg.n_layers) * sizeof(int));
    I.uniq_on = on;
    I.uniq_calls = 0;
}

double Ling32Engine::spec_unique_experts() {   // mean over the MoE layers and the verify steps with N > 1
    StageCtx& I = *p_->stages.front();
    if (!I.d_uniq || !I.uniq_calls) return 0.0;
    std::vector<int> h(m_->cfg.n_layers);
    cudaMemcpy(h.data(), I.d_uniq, h.size() * sizeof(int), cudaMemcpyDeviceToHost);
    double s = 0;
    for (int il = m_->cfg.first_k_dense; il < m_->cfg.n_layers; ++il) s += h[il];
    return s / (static_cast<double>(m_->cfg.n_moe()) * I.uniq_calls);
}

// median wall time (ms) of forward() on N tokens, repeated from the same state (checkpoint / restore)
double Ling32Engine::debug_time_forward(const int* ids, int N, int reps, std::string& err) {
    std::vector<double> t;
    checkpoint();
    for (int r = 0; r < reps + 2; ++r) {
        if (!forward(ids, N, N, nullptr, err)) return -1;
        if (r >= 2) t.push_back(last_forward_ms);
        restore();
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

bool Ling32Engine::debug_hidden(const int* ids, int n, std::vector<float>& pre, std::vector<float>& post, std::string& err, int one_by_one_from) {
    StageCtx& I = *p_->stages.front();
    if (p_->stages.size() > 1) { err = "debug_hidden runs on a single stage"; return false; }
    const int D = m_->cfg.D;
    reset();
    pre.clear();
    post.clear();
    for (int t0 = 0; t0 < n;) {
        int nn = std::min(I.Nmax, n - t0);
        if (one_by_one_from >= 0) nn = t0 >= one_by_one_from ? 1 : std::min(nn, one_by_one_from - t0);
        if (!forward(ids + t0, nn, nn, nullptr, err)) return false;
        t0 += nn;
        const size_t a = pre.size();
        pre.resize(a + static_cast<size_t>(nn) * D);
        post.resize(a + static_cast<size_t>(nn) * D);
        cudaMemcpy(pre.data() + a, I.x, static_cast<size_t>(nn) * D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(post.data() + a, I.h, static_cast<size_t>(nn) * D * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return true;
}

void Ling32Engine::spec_shutdown() {
    if (!p_) return;
    StageCtx& I = *p_->stages.front();
    cudaStreamSynchronize(I.st);
    for (auto it = I.graphs.begin(); it != I.graphs.end();) {   // the speculative cycle graphs (key >= 2^40) refer to the buffers freed below
        if (it->first >= (1LL << 40)) { cudaGraphExecDestroy(it->second); it = I.graphs.erase(it); } else ++it;
    }
    for (auto it = I.graph_seen.begin(); it != I.graph_seen.end();) { if (*it >= (1LL << 40)) it = I.graph_seen.erase(it); else ++it; }
    plain_on_ = false;
    I.spec.destroy();
    I.mtp_free();
    auto f = [](auto*& q) { if (q) { cudaFree(q); q = nullptr; } };
    f(I.snapS); f(I.snapH); f(I.tv); f(I.ti);
    if (I.h_out) { cudaFreeHost(I.h_out); I.h_out = nullptr; }
    spec_on_ = false;
}

bool Ling32Engine::spec_init(const SpecParams& p, std::string& err) {
    StageCtx& I = *p_->stages.front();
    const Cfg& c = m_->cfg;
    if (spec_on_) spec_shutdown();
    if (p_->stages.size() > 1) { err = "speculative decoding runs on a single stage (one device) for now"; return false; }
    {   // MTP drafting (the only drafter): the KDA snapshots, the verify buffers and the MTP layer buffers
        if (!p.mtp || !m_->mtp.loaded) { err = "speculative decoding needs the MTP sidecar (--mtp FILE, GpuModel::load_mtp before the engine init)"; return false; }
        I.sp = p;
        I.sB = std::max(1, std::min(p.block, 8));
        if (I.Nmax < I.sB + 1) { err = "--chunk must be at least block + 1 for speculative decoding"; return false; }
        if (I.lrows < I.sB + 1) { err = "the logits buffer (" + std::to_string(I.lrows) + " rows) is smaller than a verify batch (block + 1)"; return false; }
        if (I.regrow_on && I.dec_set.rows < I.sB + 1) { err = "scratch regrow: decode_rows (" + std::to_string(I.dec_set.rows) + ") is smaller than a verify batch (block + 1)"; return false; }
        if (opt.capture) { err = "speculative decoding is not combined with layer capture"; return false; }
        I.snap_slots = I.sB;
        I.ext_len = 3 + I.sB + 1;
        I.Kt = p.temp > 0.0f ? std::max(1, std::min(p.top_k, 64)) : 1;
        bool ok2 = I.alloc(I.snapS, static_cast<size_t>(I.n_kda) * I.snap_slots * I.S_sz, err) && I.alloc(I.snapH, static_cast<size_t>(I.n_kda) * 3 * I.C * I.ext_len, err) &&
                   I.alloc(I.tv, static_cast<size_t>(I.sB + 1) * 64, err) && I.alloc(I.ti, static_cast<size_t>(I.sB + 1) * 64, err) &&
                   cu(cudaMallocHost(reinterpret_cast<void**>(&I.h_out), 16 * sizeof(int)), "pinned", err);
        if (!ok2) return false;
        SpecParams q = p;
        q.block = I.sB;
        if (!I.spec.init(*m_, q, I.st, err) || !I.mtp_alloc(err)) return false;
        I.mtp_on = true;
        for (int j = 0; j < 10; ++j) { I.m_ms[j] = 0; I.m_ms_n[j] = 0; }
        I.m_plain_ms = 0;
        for (int j = 0; j < 10; ++j) I.m_ms_g[j] = 0;
        I.m_plain_g = 0;
        I.g_cycles = 0;
        I.tier_store = provider_ != nullptr;
        { const char* e = std::getenv("STRATA_L32_MTP_ONLINE"); I.online_ok = e && e[0] == '1'; }   // off by default: R9700 ABAB (2 pairs + a 1368-token chain) floor only 59.3-59.4 against floor + online 58.2-58.8 tok/s
        { const char* e = std::getenv("STRATA_L32_MTP_PLAIN"); I.plain_enabled = !(e && e[0] == '0'); }
        for (int j = 0; j < 10; ++j) for (int k = 0; k < 8; ++k) I.m_samp[j][k] = 0;
        if (provider_) { I.kCalSkip = 1; I.kCalNeed = 4; I.kCalMedian = true; }   // tier store: every sample is a streamed cycle; 3 steady samples per verify length, the median is the table entry
        else { I.kCalSkip = 2; I.kCalNeed = 6; I.kCalMedian = false; }
        plain_on_ = false;
        for (int j = 0; j < 9; ++j) I.m_alpha[j] = j == 0 ? 0.85f : j == 1 ? 0.65f : j == 2 ? 0.50f : j == 3 ? 0.40f : 0.30f;
        I.m_probe = 0;
        spec_on_ = true;
        sstats_ = SpecStats{};
        // HIP with NO tier store (tier A, every expert resident; integrated or discrete): NO calibration.  Measured on the Strix Halo (Windows, gfx1151): with the calibration the adaptive controller ends on
        // the plain path or drafts that are all rejected (acceptance 0.000, 29.5 tok/s); with the same adaptive controller and the calibration off (--spec-sweep ...,calibrate=0) the real request picks K from
        // the cost model and its own acceptance and runs 42.1 tok/s (acceptance 0.633, ids exact); fixed K=1 / K=2 also run 41.4 / 42.1.  The synthetic calibration cycles there cost 141..146 ms per verify of
        // 2..5 rows (real: 43.5 ms for 2 rows) or do not run as that length at all.  Every other path (CUDA, every HIP tier-store run: tier B / C, e.g. the R9700 pool) keeps its calibration.
        bool hip_no_store = false;
#if defined(STRATA_USE_HIP)
        hip_no_store = provider_ == nullptr;
#endif
        if (hip_no_store && p.adaptive && p.mtp_calibrate) {
            I.sp.mtp_calibrate = false;
            std::fprintf(stderr, "ling32: MTP: HIP, all experts resident (no tier store): the adaptive K starts from the cost model (no calibration)\n");
        }
        if (p.adaptive && p.mtp_calibrate && !hip_no_store) {   // measure the cycle time of every verify length now, once: the controller never changes its table during requests (seeded sampling stays reproducible)
            std::string e2;
            if (!spec_calibrate(e2)) std::fprintf(stderr, "ling32: MTP calibration failed (%s); the adaptive K uses the cost model\n", e2.c_str());
        }
        return true;
    }
}

bool Ling32Engine::spec_start(const int* prompt, int n, int chunk, int& first_token, std::string& err, int resume_from) {
    StageCtx& I = *p_->stages.front();
    const Cfg& c = m_->cfg;
    if (!spec_on_) { err = "spec_init first"; return false; }
    if (resume_from > 0) {
        if (pos_ != resume_from || resume_from >= n) { err = "spec_start: cannot resume at " + std::to_string(resume_from) + " (engine position " + std::to_string(pos_) + ", prompt " + std::to_string(n) + ")"; return false; }
    } else {
        reset();
        I.spec.reset();
    }
    // every request starts the K controller from the same priors: seeded sampling must not depend on the requests before it
    for (int j = 0; j < 9; ++j) I.m_alpha[j] = j == 0 ? 0.85f : j == 1 ? 0.65f : j == 2 ? 0.50f : j == 3 ? 0.40f : 0.30f;
    I.m_probe = 0;
    I.g_cycles = 0;
    plain_on_ = I.mtp_plain_wins();
    I.upd_hook = !plain_on_;
    int last_n = 0;
    // a checkpoint of the KDA state 16 tokens before the prompt end: the next request of a chat is the re-rendered conversation, which usually diverges from the shown tokens in the last template tokens of
    // this prompt, so it can still resume at the checkpoint (restore + spec_start(resume_from))
    const int cp = n - resume_from > 24 ? n - 16 : -1;
    // with a tier store the prompt runs layer-major (forward_span) as without a drafter: the experts of a layer travel once for the whole span instead of once per chunk (16K prompt, RTX 5090: 4.95 s against 11.4 s);
    // STRATA_L32_SPEC_SPAN=0 restores the chunk loop.  The MTP layer's cache rows follow each span.
    static const bool span_env = [] { const char* e = std::getenv("STRATA_L32_SPEC_SPAN"); return !(e && e[0] == '0'); }();
    const bool use_span = span_env && provider_ && !opt.capture;
    const int smax = std::max(chunk, (32768 / std::max(chunk, 1)) * std::max(chunk, 1));
    for (int t0 = resume_from; t0 < n;) {
        int nn = std::min(use_span ? smax : chunk, n - t0);
        if (cp > t0 && t0 + nn > cp) nn = cp - t0;
        if (t0 == cp) checkpoint();
        const bool last = t0 + nn >= n;
        I.mtp_next_tok = last ? -1 : prompt[t0 + nn];
        last_n = nn;
        if (use_span && nn > chunk) {
            span_spec_ = true;
            span_next_tok_ = I.mtp_next_tok;
            const bool ok = forward_span(prompt + t0, nn, last ? 1 : 0, (plain_on_ && last) ? &plain_lg_ : nullptr, err);
            span_spec_ = false;
            span_next_tok_ = -1;
            if (!ok) { I.upd_hook = false; return false; }
        } else {
            if (!forward(prompt + t0, nn, last ? 1 : 0, (plain_on_ && last) ? &plain_lg_ : nullptr, err)) { I.upd_hook = false; return false; }
        }
        t0 += nn;
    }
    if (cp < 0 && resume_from == 0) ckpt_pos_ = -1;   // a resumed short suffix keeps the older checkpoint (still a prefix of this conversation)
    I.upd_hook = false;
    I.mtp_next_tok = -1;
    if (plain_on_) {   // plain request: the first token from the host logits, exactly as a run without MTP; nothing of the speculative state is touched
        const int V = c.V;
        first_token = static_cast<int>(std::max_element(plain_lg_.begin(), plain_lg_.begin() + V) - plain_lg_.begin());
        plain_tok_ = first_token;
        I.h_dnext = 0;
        I.last_N = 1;
        I.last_a = 0;
        sstats_.first_tokens++;
        return true;
    }
    gpu::topk_rows(I.logits, 1, c.V, c.V, I.Kt, I.tv, I.ti, I.st);
    gpu::spec_first(I.spec.cfg_dev(), I.spec.state(), I.tv, I.ti, I.Kt, I.ids, I.st);
    // the last prompt row gets its MTP cache row now that its next token (the first generated one, ids[0]) exists; then the chain starts from it
    cudaStreamSynchronize(I.st);
    I.set_pos(n - 1);
    cudaStreamSynchronize(I.st);
    I.mtp_run(I.x + static_cast<size_t>(last_n - 1) * c.D, true, I.ids, 1, I.d_pos);
    I.set_pos(n);
    I.h_K = I.mtp_select_k();
    I.mtp_draft(I.h_K);
    cudaMemcpyAsync(I.h_out, I.spec.state(), 16 * sizeof(int), cudaMemcpyDeviceToHost, I.st);
    const cudaError_t e = cudaStreamSynchronize(I.st);
    if (e != cudaSuccess) { err = std::string("spec_start: ") + cudaGetErrorString(e); return false; }
    first_token = I.h_out[1];
    I.h_dnext = I.h_out[10];
    sstats_.first_tokens++;
    return true;
}

bool Ling32Engine::spec_set_sampling(float temp, float top_p, int top_k, uint64_t seed, std::string& err) {
    if (!spec_on_) { err = "spec_init first"; return false; }
    StageCtx& I = *p_->stages.front();
    if (temp > 0.0f && (top_k < 1 || top_k > 64)) { err = "speculative sampling needs 1 <= top_k <= 64"; return false; }
    I.Kt = temp > 0.0f ? top_k : 1;
    I.sp.temp = temp; I.sp.top_p = top_p; I.sp.top_k = top_k; I.sp.seed = seed;
    I.spec.set_sampling(temp, top_p, top_k, seed);
    return true;
}

void Ling32Engine::StageCtx::enqueue_cycle(int N, int K) {
    // STRATA_L32_MTP_PROF=1 (eager runs, no --graph): GPU time of the parts of a cycle, printed by mtp_controller_report()
    static const bool prof = std::getenv("STRATA_L32_MTP_PROF") != nullptr;
    cudaEvent_t e[5] = {};
    if (prof) { for (auto& ev : e) cudaEventCreate(&ev); cudaEventRecord(e[0], st); }
    snap_active = N > 1;
    enqueue_body(N, N, 0);
    snap_active = false;
    gpu::topk_rows(logits, N, c.V, c.V, Kt, tv, ti, st);
    gpu::spec_accept(spec.cfg_dev(), spec.state(), tv, ti, Kt, N, ids, spec.q_tok(), spec.q_p(), spec.q_n(), st);
    if (N > 1) gpu::kda_rollback(S_pool, snapS, hist_pool, snapH, n_kda, S_sz, C, N, snap_slots, ext_len, spec.state(), st);
    if (prof) cudaEventRecord(e[1], st);
    gpu::mtp_nxt(spec.state(), ids, N, mnxt, st);
    mtp_run(x, true, mnxt, N, d_pos);          // MTP cache rows p .. p + N - 1 (the first a + 1 are the kept ones); d_pos is still the position of the anchor token
    gpu::pos_advance(d_pos, spec.state(), st);
    if (prof) cudaEventRecord(e[2], st);
    mtp_draft(K);
    if (prof) {
        cudaEventRecord(e[3], st);
        cudaEventSynchronize(e[3]);
        float a = 0, b = 0, d = 0;
        cudaEventElapsedTime(&a, e[0], e[1]);
        cudaEventElapsedTime(&b, e[1], e[2]);
        cudaEventElapsedTime(&d, e[2], e[3]);
        prof_n[N]++; prof_verify[N] += a; prof_update[N] += b; prof_draft[N] += d;
        for (auto& ev : e) cudaEventDestroy(ev);
    }
    cudaMemcpyAsync(h_out, spec.state(), 16 * sizeof(int), cudaMemcpyDeviceToHost, st);
}

bool Ling32Engine::plain_cycle(std::vector<int>& committed, std::string& err) {
    StageCtx& I = *p_->stages.front();
    if (opt.max_ctx - pos_ < 1) { err = "context full"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    int tok = plain_tok_;
    if (!forward(&tok, 1, 1, &plain_lg_, err)) return false;
    const int V = m_->cfg.V;
    const int best = static_cast<int>(std::max_element(plain_lg_.begin(), plain_lg_.begin() + V) - plain_lg_.begin());
    committed.assign(1, best);
    plain_tok_ = best;
    I.last_N = 1;
    I.last_a = 0;
    I.h_dnext = 0;
    sstats_.cycles++;
    sstats_.committed += 1;
    sstats_.pos_hit[0]++;
    sstats_.k_used[0]++;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    sstats_.verify_ms += last_forward_ms;
    if (I.g_on() && ++I.g_cycles > 2) StageCtx::ema(I.m_plain_g, last_forward_ms);   // the real price of a plain step (online table, greedy requests under a tier store)
    return true;
}

bool Ling32Engine::spec_cycle(std::vector<int>& committed, std::string& err) {
    StageCtx& I = *p_->stages.front();
    if (!spec_on_) { err = "spec_init first"; return false; }
    if (plain_on_) return plain_cycle(committed, err);
    int N = std::min(I.h_dnext + 1, I.sB + 1);
    N = std::min(N, opt.max_ctx - pos_);
    if (N < 1) { err = "context full"; return false; }
    if (pos_ + N + kKvMargin > I.kv_cap && !I.grow_kv(pos_ + N + kKvMargin, err)) return false;   // lazy latent KV
    const int Knext = I.mtp_select_k();    // slots the end of this cycle rolls out for the next one
    const auto t0 = std::chrono::steady_clock::now();
    if (spec_inject && N > 1) {
        std::vector<int> d(N - 1, 0);
        cudaMemcpyAsync(d.data(), I.ids + 1, static_cast<size_t>(N - 1) * sizeof(int), cudaMemcpyDeviceToHost, I.st);
        cudaStreamSynchronize(I.st);
        spec_inject(N - 1, d);
        cudaMemcpyAsync(I.ids + 1, d.data(), static_cast<size_t>(N - 1) * sizeof(int), cudaMemcpyHostToDevice, I.st);
        cudaStreamSynchronize(I.st);
    }
    I.set_pos(pos_);
    if (provider_) provider_->begin_forward(N);
    I.la_enabled = opt.lookahead;
    I.pend.clear();
    const bool use_graph = opt.cuda_graph && !opt.lookahead && !provider_;
    bool done = false;
    if (use_graph) {
        const long long key = (1LL << 40) + (static_cast<long long>(I.Kt) << 24) + static_cast<long long>(N) * 64 + Knext;
        auto it = I.graphs.find(key);
        if (it == I.graphs.end() && I.graph_seen.count(key)) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            if (cudaStreamBeginCapture(I.st, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                I.enqueue_cycle(N, Knext);
                if (cudaStreamEndCapture(I.st, &g) == cudaSuccess && g && cudaGraphInstantiate(&ex, g, 0ULL) == cudaSuccess) it = I.graphs.emplace(key, ex).first;
                if (g) cudaGraphDestroy(g);
            }
            cudaGetLastError();
        }
        if (it != I.graphs.end()) {
            cudaGraphLaunch(it->second, I.st);
            done = true;
        } else {
            I.graph_seen.insert(key);
        }
    }
    if (!done) I.enqueue_cycle(N, Knext);
    const cudaError_t e = cudaStreamSynchronize(I.st);
    I.la_enabled = false;
    if (opt.lookahead && e == cudaSuccess && !(la_dbg() & 8)) I.finish_lookahead(N);
    if (provider_) provider_->end_forward();
    if (e != cudaSuccess) { err = std::string("spec_cycle: ") + cudaGetErrorString(e); return false; }
    const cudaError_t e2 = cudaGetLastError();
    if (e2 != cudaSuccess) { err = std::string("spec_cycle: ") + cudaGetErrorString(e2); return false; }
    if (I.uniq_on && N > 1) I.uniq_calls++;
    const int a = I.h_out[0];
    if (a < 0 || a > N - 1) { err = "spec_cycle: corrupt result record"; return false; }
    committed.assign(I.h_out + 1, I.h_out + 1 + a + 1);
    pos_ += a + 1;
    I.last_N = N;
    I.last_a = a;
    I.h_dnext = I.h_out[10];
    sstats_.cycles++;
    sstats_.committed += a + 1;
    sstats_.drafted += N - 1;
    sstats_.accepted += a;
    sstats_.pos_hit[std::min(a, 16)]++;
    if (N > 1) { sstats_.a0_n++; sstats_.a0_hit += a >= 1 ? 1 : 0; }
    sstats_.k_used[std::min(N - 1, 16)]++;
    I.mtp_update(N - 1, a);
    I.h_K = Knext;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    sstats_.verify_ms += last_forward_ms;
    I.mtp_cycle_time(N, Knext, last_forward_ms);
    return true;
}

bool Ling32Engine::plain_measure(std::string& err) {
    StageCtx& I = *p_->stages.front();
    if (!I.plain_enabled) return true;
    const int V = m_->cfg.V;
    std::vector<int> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + static_cast<int>((i * 2654435761u) % 20000u);
    reset();
    if (static_cast<int>(prompt.size()) > I.Nmax) return true;
    if (!forward(prompt.data(), static_cast<int>(prompt.size()), 1, &plain_lg_, err)) return false;
    int tok = static_cast<int>(std::max_element(plain_lg_.begin(), plain_lg_.begin() + V) - plain_lg_.begin());
    std::vector<double> ms;
    for (int i = 0; i < 14; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!forward(&tok, 1, 1, &plain_lg_, err)) return false;
        const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        tok = static_cast<int>(std::max_element(plain_lg_.begin(), plain_lg_.begin() + V) - plain_lg_.begin());
        if (i >= 6) ms.push_back(d);   // the first steps load the graph / the pool
    }
    std::sort(ms.begin(), ms.end());
    I.m_plain_ms = ms[ms.size() / 2];
    reset();
    return true;
}

bool Ling32Engine::spec_calibrate(std::string& err) {
    if (!spec_on_ || !p_ || !p_->stages.front()->mtp_on) return true;
    StageCtx& I = *p_->stages.front();
    std::vector<int> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + static_cast<int>((i * 2654435761u) % 20000u);
    const int chunk = std::min<int>(I.Nmax, 64);
    std::vector<int> com;
    for (int K = 0; K <= I.k_cap(); ++K) {   // (a tier store only ever runs K <= 1: the other verify lengths are not calibrated)
        I.m_force_k = K;
        int first = 0;
        bool ok = spec_start(prompt.data(), static_cast<int>(prompt.size()), chunk, first, err);
        for (int it = 0; ok && it < 24 && I.m_ms_n[K + 1] < I.kCalNeed; ++it) ok = spec_cycle(com, err);
        if (!ok) { I.m_force_k = -1; return false; }
    }
    I.m_force_k = -1;
    if (provider_ && I.sB >= 3) {   // tier store: the synthetic request's cycles hit a large pool and are flat in the rows; the real growth per extra row is read from the calibration's own endpoints
        const char* ef = std::getenv("STRATA_L32_MTP_FLOOR");   // (row 2 and the last row, which still miss), and a row in between is not priced below that line; =0 switches it off
        const int top = I.sB + 1;
        if (!(ef && ef[0] == '0') && I.m_ms[2] > 0 && I.m_ms[top] > I.m_ms[2])
            for (int r = 3; r < top; ++r) I.m_ms[r] = std::max(I.m_ms[r], I.m_ms[2] + (I.m_ms[top] - I.m_ms[2]) * (r - 2) / (top - 2));
    }
    if (!plain_measure(err)) return false;
    // the growth of a verify with the context: N rows at a small and at a large position (zeroed caches: cost only), ms per cached position
    for (int n = 0; n < 10; ++n) I.m_slope[n] = 0.0;
    I.m_cal_ctx = 64;
    const int c1 = 128, c2 = std::min(opt.max_ctx - 64, 32768);
    if (I.sp.mtp_calibrate && c2 >= 4096 && !provider_) {   // (under a tier store a decode step does not grow with the context: measured flat from 4K to 16K, and 32K-token fake contexts cost seconds)
        std::vector<int> ids(16, 1000);
        auto time_n = [&](int N, int ctx, double& ms) {
            double best = 1e30;
            for (int rep = 0; rep < 4; ++rep) {
                fake_context(ctx);
                std::vector<float> lg;
                const auto t0 = std::chrono::steady_clock::now();
                if (!forward(ids.data(), N, N, &lg, err)) return false;
                const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep > 0) best = std::min(best, d);   // the first run captures the graph
            }
            ms = best;
            return true;
        };
        for (int n = 1; n <= I.sB + 1 && n <= 9; ++n) {
            double a1 = 0, a2 = 0;
            if (!time_n(n, c1, a1) || !time_n(n, c2, a2)) return false;
            I.m_slope[n] = std::max(0.0, (a2 - a1) / static_cast<double>(c2 - c1));
        }
    }
    reset();
    sstats_ = SpecStats{};
    for (int j = 0; j < 9; ++j) I.m_alpha[j] = j == 0 ? 0.85f : j == 1 ? 0.65f : j == 2 ? 0.50f : j == 3 ? 0.40f : 0.30f;
    I.m_probe = 0;
    for (int n = 0; n < 10; ++n) I.m_ms_g[n] = I.m_ms[n];   // the online table starts as the calibrated one
    I.m_plain_g = I.m_plain_ms;
    I.g_cycles = 0;
    I.spec.set_sampling(I.sp.temp, I.sp.top_p, I.sp.top_k, I.sp.seed);   // the Philox stream of the first request starts at zero
    return true;
}

bool Ling32Engine::spec_trim_to(int fed_target, std::string& err) {
    if (!spec_on_ || !p_ || !p_->stages.front()->mtp_on) { err = "spec_trim_to: MTP speculative decoding is not active"; return false; }
    StageCtx& I = *p_->stages.front();
    const int drop = pos_ - fed_target;
    if (drop < 0) { err = "spec_trim_to: target beyond the engine position"; return false; }
    if (drop == 0) return true;
    if (I.last_N < 2 || drop > I.last_a) { err = "spec_trim_to: more than the last cycle would be dropped"; return false; }
    const int nacc = I.last_a + 1 - drop;   // rows of the last verify batch that stay
    I.spec.set_nacc(nacc, nacc - 1, nacc - 1);
    gpu::kda_rollback(I.S_pool, I.snapS, I.hist_pool, I.snapH, I.n_kda, I.S_sz, I.C, I.last_N, I.snap_slots, I.ext_len, I.spec.state(), I.st);
    const cudaError_t e = cudaStreamSynchronize(I.st);
    if (e != cudaSuccess) { err = std::string("spec_trim_to: ") + cudaGetErrorString(e); return false; }
    pos_ = fed_target;
    I.last_a = nacc - 1;
    return true;
}

std::string Ling32Engine::mtp_controller_report() const {
    if (!p_ || p_->stages.empty() || !p_->stages.front()->mtp_on) return "";
    const StageCtx& I = *p_->stages.front();
    char b[400];
    std::string s = "MTP controller: slot acceptance EMA";
    for (int j = 0; j < I.sB; ++j) { std::snprintf(b, sizeof b, " %.2f", I.m_alpha[j]); s += b; }
    if (I.m_plain_ms > 0) { std::snprintf(b, sizeof b, "; plain decode step %.1f ms (K = 0 priced at %.1f ms)%s", I.m_plain_ms, I.plain_cost_ms(), I.mtp_plain_wins() ? " (requests run plain: no K >= 1 beats it)" : ""); s += b; }
    s += "; steady cycle ms by verify rows";
    for (int n = 1; n <= I.sB + 1; ++n) { std::snprintf(b, sizeof b, " %d:%.1f(%d)", n, I.m_ms[n], I.m_ms_n[n]); s += b; }
    if (I.tier_store && I.online_ok && I.m_ms_g[1] > 0) {   // what greedy requests have learned from their own cycles
        s += "; learned for greedy requests (plain";
        std::snprintf(b, sizeof b, " %.1f), rows", I.m_plain_g);
        s += b;
        for (int n = 1; n <= I.sB + 1; ++n) { std::snprintf(b, sizeof b, " %d:%.1f", n, I.m_ms_g[n]); s += b; }
    }
    for (int n = 1; n <= I.sB + 1; ++n)
        if (I.prof_n[n]) {
            std::snprintf(b, sizeof b, "\n  GPU ms per cycle, %d verify rows (%ld cycles): verify+accept+rollback %.2f, MTP update pass %.2f, draft chain %.2f", n, I.prof_n[n], I.prof_verify[n] / I.prof_n[n], I.prof_update[n] / I.prof_n[n], I.prof_draft[n] / I.prof_n[n]);
            s += b;
        }
    return s;
}

void Ling32Engine::restore() {
    for (auto& sp : p_->stages) {
        StageCtx& I = *sp;
        if (!I.S_ck) return;
        gpu::DeviceGuard dg(I.device);
        cudaMemcpyAsync(I.S_pool, I.S_ck, I.S_sz * I.n_kda * sizeof(float), cudaMemcpyDeviceToDevice, I.st);
        cudaMemcpyAsync(I.hist_pool, I.hist_ck, I.hist_sz * I.n_kda * sizeof(float), cudaMemcpyDeviceToDevice, I.st);
        cudaStreamSynchronize(I.st);
    }
    pos_ = ckpt_pos_;
}

}  // namespace strata::ling32
