// src/q4lite/q4_attn.hpp - the QSA full-attention token mixer of Qwen4-35B-A3B (attention with the sparse indexer) on the Flash-Next kernels at the q4_lite geometry.
//
// Inputs are the OUTPUTS OF THE PROJECTIONS (float32 device, token-major):
//   q_proj [N, nh*2*hd]   per head [query (hd) | gate (hd)]
//   k_proj [N, nkv*hd], v_proj [N, nkv*hd]
//   idx_qk [N, (ixh+1)*ixd]   index_qk_proj: [ixh query heads (ixd each) | one key (ixd)]
// Output: out [N, nh*hd] = attention(selected tokens) * sigmoid(gate), i.e. what o_proj consumes.
//
// What is done here: q/k RMSNorm (gamma = 1 + w, prepared by the caller or attn_gamma_1pw), partial RoPE (first n_rot dims, rotate_half pairs, theta 1e7, text:
// all mrope streams equal the position), KV append (fp16, paged, page_size 4, identity page table), the indexer (raw keys -> mean of 4 -> RMSNorm -> RoPE at the
// group's first position -> compressed-key cache incl. the unfinished tail), group scores sum_h relu(q.k), top 512 complete groups per query (+ the unfinished tail's
// tokens), attention over exactly those tokens (softmax, GQA h / (nh / nkv)), sigmoid gate.
// Selection follows the HF reference (select_compression_indices): 512 groups (2048 tokens) + the t = n_kv % 4 tail tokens, never 2051 cells (that is the GGUF engine's
// rule): the step record is written with width = min(n_kv, 2048 + t).  For n_kv <= 2048 + t every token is selected (plain causal attention).
//
// Positions: token i of a call sits at absolute position pos0 + i; the caches hold positions [0, pos0) from earlier calls (pos0 = the engine's position).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "q4_sealkv_bw.hpp"
#include "strata/kernels/qsa_select.hpp"

namespace strata::q4lite {

struct AttnShape {
    int nh = 16, nkv = 2, hd = 256, n_rot = 64;
    int ixh = 4, ixd = 128, ixb = 4, ix_budget = 2048;
    int q_width() const { return nh * hd; }
    int kv_width() const { return nkv * hd; }
    int ix_width() const { return (ixh + 1) * ixd; }
};

inline constexpr int kAttnVerifyMax = 16;
inline constexpr int kAttnVerifyWideMax = 64;

// caches of one attention layer for max_ctx positions (max_ctx a multiple of 4)
struct AttnState {
    uint16_t* k_pool = nullptr;        // fp16 [page][kv_head][4][hd]
    uint16_t* v_pool = nullptr;
    int32_t* page_table = nullptr;     // identity, max_ctx / 4 entries
    float* ix_tail = nullptr;          // [3][ixd] raw tail keys
    float* ix_dead = nullptr;          // [ixd]
    float* ix_pooled = nullptr;        // [max_ctx / 4 + 1][ixd]
    int32_t* ix_block_pos = nullptr;   // [1]
    int max_ctx = 0;
    bool ix_elastic = false;           // Blackwell B4 fix: ix_pooled lives in KvElastic VMM pool
    int ix_init_pages = 0;             // mapped pages at init when ix_elastic == true
    // --kv int8 | fp8 | k8v4 (lane Q4-KV; the Flash-Next kv_q8 / kv_q4 pools, same layout): k_pool / v_pool are null then.
    //   int8, fp8: k_q, v_q [page][kv_head][4][hd] bytes + k_scale, v_scale [page][kv_head][4][hd/64] fp16;  k8v4: k_q + k_scale (int8 K), v_q4 (rotated q4_0 V)
    int kv_fmt = 0;                    // kKvFp16 .. kKvK8V4 (attn_kv_format() when the state was carved)
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* v_q4 = nullptr;
    uint8_t* k_q4 = nullptr;           // q4_0: K and V both rotated q4_0 (k_q4, v_q4), queries rotated, output rotated back
    SealKvState seal;                  // --kv seal4 | seal2: Blackwell Block-16 FWHT-128 + Lloyd-Max KV cache
    // STRATA_HALO_Q4 (fast form): compact INT8 indexer blocks + 16-block upper-bound envelopes (null when switch off / exact)
    void* ix_i8 = nullptr;
    void* ix_env = nullptr;
    // STRATA_HALO_Q4: true when KV pools & page_table are owned by StrixRadixPagedArena (non-identity page table)
    bool paged = false;
    // PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): opt-in semantic Ward clustering state (null/0 bytes when off)
    strata::kernels::QsaWardState ward;
};
inline bool attn_state_present(const AttnState& s) { return s.k_pool != nullptr || s.k_q != nullptr || s.k_q4 != nullptr || s.seal.k_seal != nullptr; }   // a carved attention layer (any KV format)
enum AttnKvFormat : int { kKvFp16 = 0, kKvInt8 = 1, kKvFp8 = 2, kKvK8V4 = 3, kKvQ4 = 4, kKvSeal4 = 5, kKvSeal2 = 6 };
// the process-wide KV format of every attention layer (set once before attn_state_bytes / attn_state_assign; default fp16 = the code as it was).  fp8 also flips the
// kernels' E4M3 switch.  Returns false for an unknown value.
bool attn_set_kv_format(int fmt);
int attn_kv_format();
bool attn_parse_kv_format(const char* name, int& fmt);   // fp16 | int8 | fp8 | k8v4 | q4_0
const char* attn_kv_format_name(int fmt);
size_t attn_state_bytes(const AttnShape& s, int max_ctx);               // all of the above (16 B aligned parts)
bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& out);   // carve; also fills the page table (needs a stream sync by the caller)
size_t attn_state_bytes_ext(const AttnShape& s, int max_ctx);           // Q4-ELASTIC: the same without the K / V pools (given from outside: q4_kv_elastic.hpp)
size_t attn_state_bytes_ext_ix(const AttnShape& s, int max_ctx);        // Blackwell B4 fix: without K / V AND without ix_pooled (all in KvElastic)
// one KV array of an attention layer (the pools of the current KV format: fp16 2, int8 / fp8 4, q4_0 2, k8v4 3 arrays): bytes per position and for max_ctx positions
struct KvPoolSpec { uint64_t per_cell = 0, full = 0, extra = 0; };
int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]);   // the count, in the order attn_state_assign_ext takes the pools
int attn_kv_pool_specs_ext(const AttnShape& s, int max_ctx, KvPoolSpec out[5], bool elastic_ix);
bool attn_state_assign_ext(const AttnShape& s, int max_ctx, void* base, uint8_t* const* pools, int n_pools, AttnState& out);
bool attn_state_assign_ext_ix(const AttnShape& s, int max_ctx, void* base, uint8_t* const* pools, int n_pools, int init_cells, AttnState& out);
// STRATA_HALO_Q4: paged-arena metadata only (reuses external shared KV pools + external slot page_table; paged = true)
size_t attn_state_bytes_paged_meta(const AttnShape& s, int max_ctx);
bool attn_state_assign_paged(const AttnShape& s, int max_ctx, void* meta_base, uint8_t* const* pools, int n_pools, int32_t* ext_page_table, AttnState& out);
void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream);

// A conversation snapshot or a parked conversation's KV.  `full = false` is the
// non-KV indexer state at `pos`; `full = true` also carries every KV pool page
// below `pos`.  The identity page table needs no copy.  Paged, elastic-indexer,
// seal and Ward states are refused rather than restored incompletely.
size_t attn_blob_bytes(const AttnShape& s, const AttnState& st, int pos, bool full);
bool attn_blob_io(const AttnShape& s, const AttnState& st, int pos, bool full, uint8_t* host, bool save, cudaStream_t stream);

// per-call scratch for up to max_n tokens
struct AttnScratch {
    float* q = nullptr;                // [max_n][nh*hd]  normed + roped queries
    float* k = nullptr;                // [max_n][nkv*hd]
    float* qi = nullptr;               // [max_n][ixh*ixd]
    float* raw = nullptr;              // [max_n][ixd]
    int32_t* pos = nullptr;            // [max_n * nh]  rope positions per row
    int32_t* steps = nullptr;          // [max_n][4]
    float* sel_scores = nullptr;       // [sel_batch][max_blocks]
    int32_t* sel_ids = nullptr;        // [max_n][cap]
    float* attn = nullptr;             // [max_n][nh*hd]
    float* attn_scratch = nullptr;     // attn_batch x per-query split-K partials
    float* v_rot = nullptr;            // [max_n][nkv*hd] the rotated V of --kv k8v4 / q4_0 (null otherwise)
    void* tp_buf = nullptr;            // STRATA_HALO_Q4 (fast form): two-pass INT8 QSA scratch (null when switch off / exact / max_n < 16)
    int max_n = 0, max_blocks = 0, cap = 0, sel_batch = 256, attn_batch = 32;
};
size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx);
bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& out);

struct AttnWeights {               // device fp32
    const float* q_g = nullptr;    // [hd]   1 + q_norm.weight
    const float* k_g = nullptr;    // [hd]   1 + k_norm.weight
    const float* ixq_g = nullptr;  // [ixd]  1 + q_layernorm.weight
    const float* ixk_g = nullptr;  // [ixd]  1 + k_layernorm.weight
};
void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st);   // out = 1 + w (load time)

// once per process before the first call: builds the float64 RoPE table (device) and registers it; sets STRATA_ROPE_TABLE=1 (the fast-math angles of the
// analytic path are ~1e-3 rad off at 32K).  max_pos >= the largest max_ctx.
bool attn_global_init(const AttnShape& s, int max_pos, std::string& err);
void attn_global_release();

// what a speculative window needs to be undone: the indexer's raw tail (an accepted prefix's tokens share its slots with later tokens) and the window's raw keys
struct AttnVerifyBuf {
    float* tail_save = nullptr;        // [3][ixd]
    float* raw = nullptr;              // [cap][ixd]
    float* k_save = nullptr;           // [kAttnVerifyMax][nkv*hd] normed+roped K for tree commit
    float* v_save = nullptr;           // [kAttnVerifyMax][nkv*hd] raw V for tree commit
    float* k_win = nullptr;            // [kAttnVerifyMax][nkv*hd] gathered winning K
    float* v_win = nullptr;            // [kAttnVerifyMax][nkv*hd] gathered winning V
    float* raw_win = nullptr;          // [kAttnVerifyMax][ixd]    gathered winning raw indexer keys
    int n = 0, pos0 = 0;
    int cap = kAttnVerifyMax;
};
size_t attn_verify_bytes(const AttnShape& s, int max_n = kAttnVerifyMax);
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& out, int max_n = kAttnVerifyMax);

struct AttnOptions {
    bool score_tc = true;              // tensor-core group scores on sm_80+ (3xTF32) when available; false: the FP32 warp kernel everywhere
    bool prompt_tc = true;             // tensor-core prompt attention on sm_80+ when available; false: the split-K decode kernel (any arch)
    bool ix_native = true;             // F16 raw-key native indexer append (llama-style rounding); false: per-token FP32 append (no rounding)
    bool dump_sel = false;             // keep sel_ids of the last call readable in sc.sel_ids (they always are; this only skips nothing)
};

// N tokens at pos0 .. pos0 + N - 1; N <= sc.max_n; pos0 + N <= st.max_ctx.  With vb: the window can be undone by attn_rollback (N <= kAttnVerifyMax).
bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt = AttnOptions(),
              AttnVerifyBuf* vb = nullptr);
// ---- graph-capturable single-token decode.  Everything that depends on the position lives in DEVICE memory (a step record {pos, n_kv, n_bid, width} and the rope
// positions of the rows), written by attn_decode_set_pos BEFORE each graph launch (one 1-thread kernel launch outside the graph); attn_decode_dev then launches
// only kernels whose arguments and grids are constant for the whole context (capacity-sized grids, counts read from the step record), so it can be captured once
// and replayed for every token.  Needs a warm-up call outside the capture (lazy kernel attributes): attn_decode_dev once, eagerly, before the first capture.
struct AttnDecodeDev {
    int32_t* pos = nullptr;     // [16] the position, repeated (rope positions of the 16 query rows)
    int32_t* steps = nullptr;   // [4] step record of the token
};
size_t attn_decode_dev_bytes();
bool attn_decode_dev_assign(void* base, AttnDecodeDev& out);
void attn_decode_set_pos(const AttnShape& s, const AttnDecodeDev& d, int pos, cudaStream_t stream);
bool attn_decode_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnDecodeDev& d, const float* q_proj, const float* k_proj,
                     const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err,
                     int64_t active_blocks_cap = -1);
// STRATA_HALO_Q4: single-stream batched decode across B <= 64 independent slots (zero OS threads, zero stream forks/joins;
// exact same arithmetic as per-slot decode in EXACT and FAST modes)
bool attn_decode_batch_slots(const AttnShape& s, const AttnWeights& w, const AttnState* const* sts, AttnScratch& sc,
                             const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk,
                             int B, const int* pos_of, float* out, cudaStream_t stream, std::string& err);

// ---- graph-capturable speculative windows of n = 1..16 tokens (the same idea for several tokens): positions / step records of the window in device memory
// (attn_win_set_pos, one kernel launch outside the graph), attn_window_dev = attn_run with device positions and capacity-sized grids (n is a constant of the capture),
// attn_window_commit_dev = the rollback with the accepted count read from device memory (restores the indexer's raw tail and re-appends the kept tokens).
// Warm each n up once eagerly before capturing it.
struct AttnWinDev {
    int32_t* pos_q = nullptr;     // [16 * nh]   rope positions of the query rows
    int32_t* pos_k = nullptr;     // [16 * nkv]
    int32_t* pos_i = nullptr;     // [16 * ixh]
    int32_t* steps = nullptr;     // [16][4] step records (logical pos = pos0 + depth[t])
    int32_t* posc = nullptr;      // [16] positions of the commit's re-append (-1 = skipped)
    int32_t* steps_kv = nullptr;  // [16][4] provisional KV cell step records (cell = pos0 + t)
    int32_t* steps_win = nullptr; // [16][4] winning KV cell step records (cell = pos0 + min(t, keep-1))
    int32_t* pos0_save = nullptr; // [1]     saved *pos0_dev from attn_win_set_tree_dev
};
size_t attn_win_dev_bytes(const AttnShape& s);
bool attn_win_dev_assign(const AttnShape& s, void* base, AttnWinDev& out);
void attn_win_set_pos(const AttnShape& s, const AttnWinDev& d, int pos0, int n, cudaStream_t stream);
// same, the first position being *pos0_dev + add (device memory; launch-only, capturable)
void attn_win_set_pos_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, int add, int n, cudaStream_t stream);
bool attn_window_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const float* q_proj,
                     const float* k_proj, const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err);
bool attn_window_commit_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const int32_t* keep_dev,
                            cudaStream_t stream, std::string& err);

// Blackwell Stage 9: graph-capturable m<=16 tree verify + commit (100% greedy bit-identical to T=1).
void attn_win_set_tree_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t stream);
bool attn_window_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                          const int32_t* d_anc, const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk, float* out,
                          cudaStream_t stream, std::string& err);
bool attn_window_commit_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                                 const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err);

// the state after the first n_keep tokens of the window attn_run(..., vb) processed (0 <= n_keep <= vb.n): KV needs nothing (positions are overwritten), the indexer's
// tail is restored and the kept tokens' raw keys re-appended
bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream,
                   std::string& err, const AttnOptions& opt = AttnOptions());

// PR 3.1 feature switches (off by default when env unset -> 0.2.29 byte-identical):
//   STRATA_Q4_ELASTIC_IX (exact): allocate/grow ix_pooled in 2 MiB KvElastic VMM chunks.
//   STRATA_QSA_VERIFY_SHARE (fast mode only; disabled when *_EXACT=1): share anchor QSA block selection across M=2..9 verify rows.
bool q4_elastic_ix_enabled();
bool qsa_verify_share_enabled();

}  // namespace strata::q4lite
