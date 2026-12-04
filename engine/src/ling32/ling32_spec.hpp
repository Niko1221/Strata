// src/ling32/ling32_spec.hpp - speculative decoding of Ling-3.2-Air (CUDA): the parameters and statistics of a speculative run, the device-resident record of the cycle (result record, sampling
// config, the draft distributions q) and the device-side steps shared by every drafter: the on-GPU accept / rejection-sampling kernel, the KDA rollback after a rejected tail, the position advance
// and the MTP drafting helpers.  The drafter is the upstream MTP layer of the sidecar (Ling-3.2-Air-MTP.strata); the engine runs it (ling32_engine.cu: update pass over the verify rows, K chained steps).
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
    int block = 4;                 // K_max: drafts per cycle (<= 8)
    // the adaptive controller: K per cycle from the measured cycle time of every verify length and the per-slot acceptance (see StageCtx::mtp_select_k)
    bool adaptive = false;
    int tier = 0;                  // 0 = Mode A (all experts resident), 1 = Mode B (card + pinned RAM), 2 = Mode C (NVMe)
    int experts_per_layer = 512;   // routed experts per layer that stay on the card
    bool turbo_ssd = false;
    int snap_slots = 0;            // set by the engine
    bool mtp = true;               // MTP drafting (the only drafter)
    bool mtp_calibrate = true;     // the adaptive K times every verify length once at spec_init and then keeps the table
    float mtp_step_cost = 0.07f;   // cost model used only when the calibration is off: one MTP step relative to a decode step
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
    int out[16];            // [0] accepted drafts a, [1..a+1] committed tokens (a drafts then the bonus), [10] drafts of the next block, [11] first-token flag, [12] n verified rows, [13..15] spare
    int nacc;               // rows of the last verify batch that are kept (a + 1)
    int hrow, grow;         // row of the final-normed hidden / of the conditioning rows that is the anchor position
    int dnext;              // verify length of the next cycle minus one
    int pad[3];
    unsigned long long ctr; // Philox counter (one per cycle)
};

struct SpecCfgDev {
    float temp, top_p;
    int top_k, block;
    unsigned long long seed;
};

}  // namespace strata::ling32

namespace strata::ling32::gpu {

// top-K of rows of x (row r starts at x + r * stride), sorted by (value desc, index asc): ov[r][K], oi[r][K].  K <= 64.
void topk_rows(const float* x, int rows, int V, long stride, int K, float* ov, int* oi, cudaStream_t s);

}  // namespace strata::ling32::gpu

namespace strata::ling32 {

// The device-side record of a speculative run: result record, sampling config, the draft distributions q of the last block.
class SpecState {
public:
    ~SpecState() { destroy(); }
    bool init(const GpuModel& m, const SpecParams& p, cudaStream_t st, std::string& err);
    void destroy();
    void reset();                                     // enqueued
    void set_sampling(float temp, float top_p, int top_k, uint64_t seed);   // per request: the sampling of the draft and of the accept kernel (temp <= 0: greedy); restarts the Philox stream
    void set_nacc(int nacc, int hrow, int grow);      // enqueue: the kept rows and the anchor rows

    SpecDevState* state() const { return d_st_; }
    const SpecCfgDev* cfg_dev() const { return d_cfg_; }
    // the draft distributions q of the last block, device: q_tok [B][64], q_p [B][64], q_n [B]
    const int* q_tok() const { return q_tok_; }
    const float* q_p() const { return q_p_; }
    const int* q_n() const { return q_n_; }
    int block() const { return B_; }
    SpecParams params;

private:
    cudaStream_t st_ = nullptr;
    int B_ = 4;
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
// the one-block helper of the host tests
void spec_unit_probs(const float* vals, int n, float temp, float top_p, float* pn, int* cut, cudaStream_t s);

// ---- MTP drafting helpers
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
