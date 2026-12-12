// src/q4lite/q4_mixers.hpp - the token mixers of Qwen4: GatedDeltaNet (30 layers) and QSA attention with indexer (10 layers).
//
// The engine hands a mixer the hyper-connection-mixed input x [N, D] (float32, device) of layer il and gets y [N, D] back (the output projection included):
//   GDN   : in_proj_qkv / in_proj_z (S6_K) and in_proj_a / in_proj_b (fp32) projections -> causal conv + silu -> L2-normed q/k, delta rule -> gated RMSNorm -> out_proj (S8_K)
//   attn  : q_proj (query | gate per head) / k_proj / v_proj, q/k RMSNorm (1 + w), partial RoPE, KV append, indexer (index_qk_proj -> compressed keys -> top groups),
//           attention over the selected tokens, sigmoid gate, o_proj
// The projections are run with strata::ling32::gpu::gemv_sk (S_K) / gemv_f32 on the weights of the GpuModel; the implementation of this class may use any
// kernels (the Flash-Next kernels compiled at the q4_lite geometry, or new ones).  All state (recurrent S, conv history, KV, compressed keys) belongs to it.
// FWHT-128 DOMAIN: every dense S_K weight of Qwen4 (all projections, embed, lm_head, hc, shared expert, PLE, indexer) is stored in the FWHT-128 domain on its K axis
// (the packer quantises W @ H128).  So the input of every S_K projection must be rotated first: xr = fwht128(x) per 128-block (strata::ling32::gpu::fwht128), and the
// input of o_proj / out_proj (the attention / GDN output) too.  The engine passes both x (true domain, for the BF16 in_proj_a/b) and xr (rotated, for the S_K ones).
// N tokens at positions pos0 .. pos0 + N - 1 (text: the three mrope streams all equal the position).
#pragma once

#include "q4_engine.hpp"

namespace strata::q4lite {

class Mixers {
public:
    virtual ~Mixers() = default;
    // allocate state for `opt.max_ctx` positions and scratch for `opt.max_tokens` tokens; may use the model's weights
    virtual bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) = 0;
    virtual void destroy() = 0;
    virtual void set_pass(int p) { (void)p; }                        // the owner's Loop: the core pass the next gdn() / attn() calls belong to (0 = the stock state)
    virtual void reset() = 0;                                        // position 0: zero recurrent state / histories / KV
    virtual bool gdn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) = 0;
    virtual bool attn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) = 0;
    // speculative verify support (MTP): state after the first n_keep of the last forward()'s N tokens (positions pos0 .. pos0 + n_keep - 1)
    virtual void checkpoint() {}                                    // snapshot of the state before a verify batch
    virtual bool rollback(int pos0, int n_keep, std::string&) { (void)pos0; (void)n_keep; return false; }
    virtual bool rollback_on_stream(int pos0, int n_keep, cudaStream_t s, std::string& err) { (void)s; return rollback(pos0, n_keep, err); }
    virtual size_t state_bytes() const { return 0; }
    // ---- batch slots (--parallel N, EngineOptions::slots): independent sequences, each with its own GDN / conv / KV state.  set_slot(k) picks the slot every later call (gdn, attn, graph /
    // window calls, ensure_ctx) works on; reset_slot(k) empties one slot (reset() empties all).  gdn_batch / attn_batch run ONE decode token of each of B rows from different slots:
    // row r of x / xr / y is slot slots[r] at position pos[r]; the projections run once over the rows, the recurrences per slot.  Speculative windows (MTP) exist for slot 0 only.
    virtual int slots() const { return 1; }
    virtual void set_slot(int k) { (void)k; }
    virtual void reset_slot(int k) { (void)k; reset(); }
    // ---- slot files (SAVE / RESTORE, BSAVE / BRESTORE): slot k's conversation written out and read back.  slot_flush commits a window an earlier forward left
    // pending (the next forward would accept it in full the same way); slot_regions lists the device memory that holds the slot's first `pos` positions, always in the
    // same order (a restore reads the regions back in that order: the caller has mapped the KV for `pos` positions first, ensure_ctx); slot_restored sets the slot's
    // layers at `pos` after the regions were read back.  false with err: this state cannot be written out (a paged arena, the Loop, a KV format without a flat prefix).
    struct Region { void* p = nullptr; size_t bytes = 0; };
    virtual bool slot_flush(int k, cudaStream_t s, std::string& err) { (void)k; (void)s; err = "slot files: not supported"; return false; }
    virtual bool slot_regions(int k, int pos, std::vector<Region>& out, std::string& err) { (void)k; (void)pos; (void)out; err = "slot files: not supported"; return false; }
    virtual void slot_restored(int k, int pos) { (void)k; (void)pos; }
    virtual bool gdn_batch(int il, const float* x, const float* xr, int B, const int* slots, const int* pos, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)B; (void)slots; (void)pos; (void)y; (void)s; err = "gdn_batch: not supported"; return false;
    }
    virtual bool attn_batch(int il, const float* x, const float* xr, int B, const int* slots, const int* pos, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)B; (void)slots; (void)pos; (void)y; (void)s; err = "attn_batch: not supported"; return false;
    }
    // the joint read of several prompts (BCO): rows [row0[j], row0[j] + n[j]) of x / xr / y are n[j] consecutive prompt tokens of slot slots[j], starting at position pos[j].  The projections run once
    // over all N rows; each segment's recurrence / attention runs on its own slot's state with the single-slot prefill kernels (N = n[j]).
    virtual bool gdn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots, const int* row0, const int* n, const int* pos, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)N; (void)nseg; (void)slots; (void)row0; (void)n; (void)pos; (void)y; (void)s; err = "gdn_seg: not supported"; return false;
    }
    virtual bool attn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots, const int* row0, const int* n, const int* pos, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)N; (void)nseg; (void)slots; (void)row0; (void)n; (void)pos; (void)y; (void)s; err = "attn_seg: not supported"; return false;
    }
    // Q4-ELASTIC: the KV pools hold at least cells positions (elastic pools map more chunks, taken from the expert tier); call between forward() calls, nothing in flight
    virtual bool ensure_ctx(int cells, std::string& err) { (void)cells; (void)err; return true; }
    // after a run of CUDA-graph decode steps (the GDN layers were not called on the host): bring the GDN layers' host position counters to `pos`
    virtual void sync_gdn_pos(int pos) { (void)pos; }
    // CUDA-graph decode (N = 1): decode_graph_ok() says the attention layers can be captured.  Before EVERY graph launch (also the first) call set_decode_pos(pos, s) on the
    // launch stream (one tiny kernel: the position and step record live in device memory); attn_decode() is attn() for N = 1 at that device position: it launches only kernels
    // with constant arguments and grids, so it may be inside a stream capture and replayed for every token (the host position argument is gone).  Do the first call eagerly
    // (warm-up) before capturing; Mixers::init already warms the kernels up once.
    virtual bool decode_graph_ok() const { return false; }
    virtual void set_decode_active_blocks(int64_t active_blocks) { (void)active_blocks; }
    virtual bool set_decode_pos(int pos, cudaStream_t s, std::string& err) { (void)pos; (void)s; err = "decode graphs are not supported by these mixers"; return false; }
    virtual bool attn_decode(int il, const float* x, const float* xr, float* y, cudaStream_t s, std::string& err) { (void)il; (void)x; (void)xr; (void)y; (void)s; err = "attn_decode: not supported"; return false; }
    // CUDA-graph speculative windows of n = 1..16 tokens (verify without state change + commit with a DEVICE keep count).  Per window:
    //   set_window_pos(pos, n, s)            before EVERY launch of a window graph (one kernel: positions / step records of the n tokens in device memory)
    //   gdn_window / attn_window (il, x, xr, n, y, s, err)   inside the capture of the window: like gdn()/attn() in verify mode at the device position (the GDN state, the conv history
    //                                        and the indexer's raw tail are NOT advanced; the inputs of a commit are kept), launch-only with constant grids (n is a constant of the capture)
    //   commit_window(n, keep_dev, s, err)   after acceptance: all GDN layers (conv history + recurrent state of the first *keep_dev tokens) and all attention layers (indexer tail restored,
    //                                        kept tokens re-appended); keep_dev = DEVICE int32 in [0, n]; launch-only, capturable as one graph per n
    //   window_committed(pos0, n_keep)       host bookkeeping after the engine has read the accepted count (position trackers)
    // Each n needs one eager warm-up (Mixers::init does n = 2, 3, 4).  window_graph_ok(n) is false when the warm-up failed.
    virtual bool window_graph_ok(int n) const { (void)n; return false; }
    virtual bool set_window_pos(int pos, int n, cudaStream_t s, std::string& err) { (void)pos; (void)n; (void)s; err = "windows: not supported"; return false; }
    virtual bool gdn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) { (void)il; (void)x; (void)xr; (void)n; (void)y; (void)s; err = "windows: not supported"; return false; }
    virtual bool attn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) { (void)il; (void)x; (void)xr; (void)n; (void)y; (void)s; err = "windows: not supported"; return false; }
    virtual bool commit_window(int n, const int32_t* keep_dev, cudaStream_t s, std::string& err) { (void)n; (void)keep_dev; (void)s; err = "windows: not supported"; return false; }
    virtual void window_committed(int pos0, int n_keep) { (void)pos0; (void)n_keep; }
    // Blackwell Stage 9: graph-capturable m<=16 tree verify + commit (100% greedy bit-identical to T=1)
    virtual bool set_window_tree_dev(const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t s, std::string& err) {
        (void)pos0_dev; (void)d_depth; (void)n; (void)s; err = "tree windows: not supported"; return false;
    }
    virtual bool gdn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)n; (void)d_parent; (void)d_gdn_save; (void)d_gdn_load; (void)y; (void)s; err = "tree windows: not supported"; return false;
    }
    virtual bool attn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_anc, float* y, cudaStream_t s, std::string& err) {
        (void)il; (void)x; (void)xr; (void)n; (void)d_anc; (void)y; (void)s; err = "tree windows: not supported"; return false;
    }
    virtual bool commit_window_tree(int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t s, std::string& err) {
        (void)n; (void)d_win_slots; (void)keep_dev; (void)s; err = "tree windows: not supported"; return false;
    }
    // Blackwell Stage 3: single-stream graph-capturable batched serving (C1..C64, Defect B8 fix)
    virtual bool batch_graph_ok() const { return false; }
    virtual bool batch_prepare_dev(const int* slots, const int* pos, int B, cudaStream_t s, std::string& err) { (void)slots; (void)pos; (void)B; (void)s; err = "batch_graph: not supported"; return false; }
    virtual bool gdn_batch_dev(int il, const float* x, const float* xr, int B, float* y, cudaStream_t s, std::string& err) { (void)il; (void)x; (void)xr; (void)B; (void)y; (void)s; err = "gdn_batch_dev: not supported"; return false; }
    virtual bool attn_batch_dev(int il, const float* x, const float* xr, int B, float* y, cudaStream_t s, std::string& err) { (void)il; (void)x; (void)xr; (void)B; (void)y; (void)s; err = "attn_batch_dev: not supported"; return false; }
    virtual void batch_committed(const int* slots, const int* pos, int B) { (void)slots; (void)pos; (void)B; }
};

// Defined by the implementation (q4_mixers_fn.cu): a new instance of the production mixers
std::unique_ptr<Mixers> make_mixers();

}  // namespace strata::q4lite
