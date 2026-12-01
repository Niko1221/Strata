// src/ling32/ling32_dfly.hpp - the DFly-L5-B8 speculative drafter of Ling-3.2-Air (CUDA): the drafter forward pass, the screen head, D-cut,
// the on-GPU accept / rejection-sampling kernel and the state-rollback kernel of the speculative cycle (P3).
//
// The maths is the hand-off pack's python_golden_ref/ling32_squant_dfly_drafter.py (LingDFlyDrafter), checked against the NumPy float64 reference
// tests/ling32/ling32_dflyref.py:
//   conditioning  c_p = fc_proj([h5; h17; h23; h29; h41]_p) + b;  g_p^(i) = RMSNorm(c_p + sum_j softmax(w_fuse[i])[j] h_j_p; cond_norms[i])
//   anchor        z0 = eh_proj([RMSNorm(embed(x_c); enorm); RMSNorm(h_final_t; hnorm)]);  z_b = z0 + slot_pos_emb[b]            (b = 0..B-1)
//   5 layers      zc = RMSNorm(z; ln1) + cond_proj(g^(i)_t);  block-parallel (non-causal) MLA over [prefix rows of g^(i) ; block rows of zc], no rotary;
//                 gated by sigmoid(g_proj zc); z += dense(.); z += down(silu(gate(RMSNorm(z; ln2))) * up(.))
//   head sweep    for slot k (left to right): zh = z_k + hc_down(silu(hc_gate(cat)) * hc_up(cat)),  cat = [RMSNorm(z_k; hc_z); RMSNorm(embed(prev tok); hc_e)];
//                 h = RMSNorm(zh; final_norm); conf_k = sigmoid(conf_w . h + conf_b); logits = the 64K screen head (S4_K); token = argmax / a sample
//                 of the top-64 screen candidates rescored with the exact lm_head rows.
// The prefix KV of the five draft layers is cached in the ABSORBED form (512 latent + 64 rope values per row and layer, no rotary, kv_b_proj absorbed into q and
// the output exactly like the target's MLA); the training code expands kv_b_proj over every context row, which is the same function.
#pragma once

#include "ling32_model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::ling32 {

struct SpecParams {
    // the target's sampling (the baseline sampler of strata-ling32: top-k, then temperature softmax, then top-p, renormalised); temp <= 0 is greedy
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;                 // 1..64 when temp > 0
    uint64_t seed = 1;
    // drafting
    int block = 8;                 // K_max: slots rolled out per cycle (<= the file's block size); the backbone always runs all of them
    float cut = 0.0f;              // D-cut: slot k is verified while confidence product c_0 * ... * c_k >= cut (0: always verify the whole block)
    int ctx_window = 96;           // conditioning rows the drafter attends to: the 96-row ring it was trained on (0 = all rows kept)
    bool rerank = true;            // rescore the 64 screen candidates with the exact lm_head rows
    int tap_after = 1;             // 1: the residual after the tap layer (default), 0: the residual entering it
    // the maker's online controller (guide 4.4): K_max per cycle from the EMA of the first-token acceptance and the memory tier
    bool adaptive = false;
    int tier = 0;                  // 0 = Mode A (all experts resident), 1 = Mode B (card + pinned RAM), 2 = Mode C (NVMe)
    int experts_per_layer = 512;   // routed experts per layer that stay on the card (the tier-aware bypass reads it)
    bool turbo_ssd = false;
    bool fuse = true;              // one kernel for the whole attention of a draft layer
    bool split = true;             // split-K S4_K GEMV for the drafter's few-token projections (the generic kernel is latency bound there)
    bool q8 = false;               // Q8_1 activations + dp4a for the backbone's 8-row projections (drafts only)
    bool tc = false;                // tensor-core GEMM for the backbone's 8-row projections (drafts only: the verify is exact either way)
    int tap_norm = 0;              // bit j: tap j goes through the target's final RMSNorm first (HF output_hidden_states applies it to the last layer's output)
    int snap_slots = 0;            // set by the engine
    // MTP drafting (the upstream MTP layer from the sidecar, chained K times): spec_init(mtp = true); block = K_max (<= 8); the cost model of the adaptive K (verify cost of T rows relative to one decode step, one MTP step relative to one decode step)
    bool mtp = false;
    bool mtp_calibrate = true;     // the adaptive K measures the steady cycle time of every verify length first (a few cycles per length) and uses the measurements
    float mtp_step_cost = 0.07f;
    float mtp_verify_cost[9] = {1.00f, 1.00f, 1.21f, 1.46f, 1.58f, 1.95f, 2.20f, 2.45f, 2.70f};   // index T = verify rows
};

struct SpecStats {
    long cycles = 0;               // verify steps
    long committed = 0;            // tokens emitted by cycles (accepted drafts + bonus)
    long drafted = 0;              // draft tokens that went into a verify
    long accepted = 0;             // of them accepted
    long pos_hit[17] = {};         // accepted-length histogram
    long first_tokens = 0;
    long a0_n = 0, a0_hit = 0;     // cycles that drafted, and those whose first draft was accepted (alpha_0)
    long k_used[17] = {};          // verify lengths (drafts verified) per cycle
    double draft_ms = 0, verify_ms = 0;
    double alpha0() const { return a0_n ? static_cast<double>(a0_hit) / a0_n : 0.0; }
    double acceptance() const { return drafted ? static_cast<double>(accepted) / drafted : 0.0; }
    double tokens_per_verify() const { return cycles ? static_cast<double>(committed) / cycles : 0.0; }
};

// Device-resident scalars of the speculative cycle (one allocation, 64 B result record first so it can be copied to the host in one go)
struct SpecDevState {
    int out[16];            // [0] accepted drafts a, [1..a+1] committed tokens (a drafts then the bonus), [10] D of the next block, [11] first-token flag, [12] n verified rows, [13..15] spare
    int len;                // rows in the drafter's cache
    int nacc;               // rows of the last verify batch that are kept (a + 1; the prompt chunk size for a prefill update)
    int hrow, grow;         // row of the final-normed hidden / of the conditioning rows that is the anchor position
    int dnext;              // verify length of the next cycle minus one
    int pad[2];
    float conf[16];         // confidences of the drafted slots
    unsigned long long ctr; // Philox counter (one per cycle)
};

struct SpecCfgDev {
    float temp, top_p;
    int top_k, block;
    float cut;
    int ctx_window;
    int rerank;
    int pad;
    unsigned long long seed;
};

}  // namespace strata::ling32

namespace strata::ling32::gpu {

// top-K of rows of x (row r starts at x + r * stride), sorted by (value desc, index asc): ov[r][K], oi[r][K].  K <= 64.
void topk_rows(const float* x, int rows, int V, long stride, int K, float* ov, int* oi, cudaStream_t s);

}  // namespace strata::ling32::gpu

namespace strata::ling32 {

// random-matrix test of the N = 4..8 GEMV kernels (r4 / weight-streaming) against the row-per-warp reference; returns the failure count, the report has one line per case
int dfly_gemv_selftest(std::string& report);

class DflyDrafter {
public:
    ~DflyDrafter() { destroy(); }
    bool init(const GpuModel& m, const SpecParams& p, int max_rows, int max_ctx, cudaStream_t st, std::string& err);
    // MTP mode: only the device-side record of the speculative cycle (result record, sampling config, the draft distributions q of up to p.block slots); the drafting itself is the engine's
    bool init_mtp(const GpuModel& m, const SpecParams& p, cudaStream_t st, std::string& err);
    void destroy();
    void reset();                                     // empty cache (enqueued)

    // enqueue: the conditioning rows of `rows` tap rows ([rows][n_taps][D], row r is the target position pos0 + r) are appended at cache rows len .. len + rows - 1.
    // The cache length does not move until commit() (a speculative verify keeps only the first nacc rows).
    void update(const float* taps, int rows);
    void commit();                                    // len += nacc
    void set_sampling(float temp, float top_p, int top_k, uint64_t seed);   // per request: the sampling of the draft and of the accept kernel (temp <= 0: greedy)
    void set_nacc(int nacc, int hrow, int grow);      // enqueue: the kept rows and the anchor rows (prefill chunks: nacc = rows, hrow 0, grow rows - 1)
    // enqueue: draft a block.  hfin: the final-normed hidden rows of the target (row *hrow is the anchor position's); ids[0] is the anchor token x_c.
    // Writes ids[1..block], conf, the q records and dnext.
    void draft(const float* hfin, int* ids, int K = -1);   // K: slots rolled out (0..params.block; -1 = params.block); the backbone always runs the whole block

    SpecDevState* state() const { return d_st_; }
    const SpecCfgDev* cfg_dev() const { return d_cfg_; }
    // the draft distributions q of the last block, device: q_tok [B][64], q_p [B][64], q_n [B]
    const int* q_tok() const { return q_tok_; }
    const float* q_p() const { return q_p_; }
    const int* q_n() const { return q_n_; }
    int block() const { return B_; }
    const std::vector<int>& taps() const { return taps_; }
    // debug / tests (blocking): the z block after the five layers, the corrected hidden, the screen logits of the last sweep slot, the cache rows
    bool debug_block(std::vector<float>& z, std::vector<float>& hout, std::vector<float>& conf, std::vector<float>& screen_last);
    bool debug_cache(int layer, int rows, std::vector<float>& out);
    int cache_len();                                  // blocking
    SpecParams params;
    std::string profile_report(const float* hfin, int* ids, int K, int reps);   // per-stage GPU time of draft(K)
    bool prof = false;
    std::vector<std::pair<std::string, cudaEvent_t>> marks;
    bool debug_keep = false;                          // keep the per-slot hidden / screen logits for debug_block

private:
    struct Buf;
    Buf* b_ = nullptr;
    const GpuModel* m_ = nullptr;
    cudaStream_t st_ = nullptr;
    int B_ = 8, D_ = 0, H_ = 0, KL_ = 0, rope_ = 0, nope_ = 0, vh_ = 0, I_ = 0, Vs_ = 0, cap_ = 0, nmax_ = 0, rows_max_ = 0, nt_ = 5;
    std::vector<int> taps_;
    SpecDevState* d_st_ = nullptr;
    SpecCfgDev* d_cfg_ = nullptr;
    int* q_tok_ = nullptr;
    float* q_p_ = nullptr;
    int* q_n_ = nullptr;
};

}  // namespace strata::ling32

namespace strata::ling32::gpu {

// The accept / sample step of a verify batch of N rows (ids[0] = x_c, ids[1..N-1] drafts).  Reads the top-K of every target row (tv, ti: [N][K], K = max(1, top_k)),
// the draft records, writes the result record, ids[0] = the bonus token (the next anchor), nacc / hrow / grow and advances the cycle counter.
void spec_accept(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int N, int* ids, const int* q_tok, const float* q_p, const int* q_n, cudaStream_t s);
// Samples the first token from the top-K of one row (tv, ti: [K]); writes ids[0] and the result record.
void spec_first(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int* ids, cudaStream_t s);
// KDA rollback after a verify of N rows with per-token snapshots: S[k] <- snap[k][a] and the conv history from hist_ext, when a < N - 1 (a = nacc - 1).
void kda_rollback(float* S_pool, const float* snap, float* hist_pool, const float* hist_ext, int n_kda, size_t S_sz, int C, int N, int slots, int ext_len, const SpecDevState* st, cudaStream_t s);
// *d_pos += nacc
void pos_advance(int* d_pos, const SpecDevState* st, cudaStream_t s);
// diagnostics: *out += the number of distinct experts among the P routed (token, slot) pairs of a layer
void count_unique(const int* ridx, int P, int n_exp, int* out, cudaStream_t s);
// the one-block helpers of the host tests
void spec_unit_probs(const float* vals, int n, float temp, float top_p, float* pn, int* cut, cudaStream_t s);

// ---- MTP drafting helpers (ling32_dfly.cu)
// cat[r] = [ RMSNorm(E[r]; wen) ; RMSNorm(t_r; whn) ] with t_r = RMSNorm(X[r]; wfin) when wfin != null (the trunk's pre-norm residual), else X[r] (the MTP layer's own output)
void mtp_cat(const float* E, const float* X, const float* wfin, const float* wen, const float* whn, float eps, float* cat, int N, int D, cudaStream_t s);
// nxt[i] = the token that follows verify row i: the committed token i (i <= a) of the result record, else a filler
void mtp_nxt(const SpecDevState* st, const int* ids, int N, int* nxt, cudaStream_t s);
// *dst = *d_pos + off
void mtp_pos(const int* d_pos, int off, int* dst, cudaStream_t s);
// dst = row (row_fixed >= 0 ? row_fixed : st->out[0]) of src [.][D]
void mtp_gather(const float* src, const SpecDevState* st, int row_fixed, int D, float* dst, cudaStream_t s);
// draft token of chain slot `slot` from the top-64 (cv sorted descending, ci token ids) of the MTP logits: greedy / sampled like the target (top-k, temperature, top-p); ids[slot + 1], q records
void mtp_pick(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s);
// the verify length of the next cycle: st->dnext = st->out[10] = K
void mtp_setk(SpecDevState* st, int K, cudaStream_t s);
// the same pick when the candidates come from a low-bit copy of the head: their logits are recomputed with the exact S8_K head rows (head [V, D] superblocks) against the hidden hout, then sorted and drawn
void mtp_pick_rr(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, const uint8_t* head, int D, const float* hout, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s);

}  // namespace strata::ling32::gpu
