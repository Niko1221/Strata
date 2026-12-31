// engine/sycl/include/strata/kernels/verify_kernels.hpp
// SYCL shadow of include/strata/kernels/verify_kernels.hpp: allows STRATA_WINDOW_MAX_T=128
// without exceeding the 2048-byte kernel argument limit on GdnGroups/GdnConvGroups.
#pragma once

#include "strata/kernels/window_limits.hpp"

#ifdef STRATA_Q4_LITE
#include <cstdint>

namespace strata::kernels {

// The Qwen4 verifier must use the same GDN output quantizer for
// single-row state commits and for multi-row verification.
bool b70_wave2_enabled();
bool b70_esimd_quantize_q8_1(const float* x, void* x_q8_1, int n_total, void* stream);
#else
#include <cstdint>

namespace strata::kernels {

#ifdef STRATA_Q4_LITE
// The Qwen4 verifier must use the same GDN output quantizer for
// single-row state commits and for multi-row verification.
bool b70_wave2_enabled();
bool b70_esimd_quantize_q8_1(const float* x, void* x_q8_1, int n_total, void* stream);
#endif
#endif

inline constexpr int kVerifyMaxT = kWindowMaxT;
inline constexpr int kVerifyLongT = kVerifyMaxT > kVerifyNarrowT ? kVerifyMaxT : 2 * kVerifyMaxT;
inline constexpr int kGdnGroupsMax = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false);

struct GdnConvGroups {
    float* conv[kGdnGroupsMax] = {};
    int first[kGdnGroupsMax] = {};
    int ntok[kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnConvGroups) <= 2048, "kernel param limit");
void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream);
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);
void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream);
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// gdn_ab_multi from its two projections: the caller ran alpha and beta (and added an adapter to them).
void gdn_ab_epilogue(const float* alpha, const float* beta_in, const float* dt, const float* ssm_a,
                     float* gate, float* beta_out, int h_v, int n_tok, void* stream);

struct GdnGroups {
    float* state[kGdnGroupsMax] = {};
    const int32_t* keep[kGdnGroupsMax] = {};
    int first[kGdnGroupsMax] = {};
    int ntok[kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnGroups) <= 2048, "kernel param limit");
void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_only = false);
void gdn_step_norm_groups_q8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                             void* stream, bool state_only, void* xq_out);

inline constexpr int kGdnDeferredR = 8;
inline constexpr int kGdnDeferredS = 128;
struct GdnDeferredHead {
    int32_t count;
    float g[kGdnDeferredR];
    float k[kGdnDeferredR][kGdnDeferredS];
    float delta[kGdnDeferredR][kGdnDeferredS];
};
struct GdnDeferredGroups {
    float* state[kGdnGroupsMax] = {};
    GdnDeferredHead* deferred[kGdnGroupsMax] = {};
    int first[kGdnGroupsMax] = {};
    int ntok[kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnDeferredGroups) < 3800, "kernel argument limit");
void gdn_step_norm_groups_deferred(const GdnDeferredGroups& groups, const float* h, int conv_channels,
                                   const float* gate, const float* beta, const float* z, const float* gamma,
                                   float eps, float* y, int h_k, int h_v, void* stream);
void gdn_deferred_flush(float* state, GdnDeferredHead* deferred, int h_v, void* stream);
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, void* xq_out = nullptr);
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
#ifdef STRATA_Q4_LITE
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream,
                       bool defer_state = false);
#else
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream);
#endif

// SYCL-only: replay the accepted prefix and write recurrent state without output rows.
void gdn_commit_state_multi(float*, const float*, int, const float*, const float*,
                            int, int, int, const int32_t*, void*);

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream);

struct L2PrefetchSet {
    static constexpr int kMax = 32;
    unsigned long long ptr[kMax];
    unsigned long long bytes[kMax];
    unsigned first_chunk[kMax + 1];
    int n = 0;
    unsigned long long total_bytes = 0;
    void add(const void* p, unsigned long long b) {
        if (p == nullptr || b < 16 || n >= kMax) return;
        const unsigned long long a = (unsigned long long) (uintptr_t) p;
        const unsigned long long lo = a & ~15ull;
        ptr[n] = lo;
        bytes[n] = (b + (a - lo)) & ~15ull;
        total_bytes += bytes[n];
        ++n;
    }
};
void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream);
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream);
void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop = nullptr);
void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream);
void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream);
void gpu_stamp(unsigned long long* buf, int i, void* stream);
void gpu_noop(void* stream);
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream);

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err = nullptr,
                   bool allow_partial = false);
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream);
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream);
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream);
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream);

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream);
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream);
void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream);
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream);
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2);
void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream);
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream);
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2);

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream);
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs = nullptr,
                float* out_p = nullptr);
void force_token(int32_t* tok, const int32_t* force, int j, void* stream);
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream);
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream);
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream);
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
uint64_t argmax_rows_scratch_bytes(int n_rows);
void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream);
void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val,
                         int32_t* out_idx, void* stream);
void argmax_merge_halves(const float* v0, const int32_t* i0, const float* v1, const int32_t* i1, int n_rows,
                         int32_t* out, void* stream);
void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream);
uint64_t row_top_prob_scratch_bytes(int n_rows);
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream);
inline constexpr int kNonfiniteBlocks = 16;
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream);
bool multi_block_head_ops();
bool argmax_rows_wanted();
void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream);
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);
void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream);

#ifdef STRATA_Q4_LITE
/// Tile each head in place between Qwen4 verification calls.
void gdn_qwen4_begin(float* state, int64_t stride, int layers, void* stream);
/// Apply the last accepted rows and restore the session layout, even for an empty prefix.
void gdn_qwen4_finish(float* state, int64_t stride, const GdnDeferredHead* records,
                       int layers, int count, void* stream);

// The verifier can supply the raw input for a read-only speculative
// convolution. A one-row commit always advances its history separately.
struct Qwen4GdnConv {
    const float* history = nullptr;
    const float* qkv = nullptr;
    const float* weights = nullptr;
};

/// Qwen4 Battlemage verification. With history, apply the accepted prefix
/// first and save this window's proposals. Only an accepted prefix or
/// a one-token self-commit can update state. When xq_out is present, emit the
/// selected standalone quantizer's Q8_1 image. The B70 Wave-2 variant requires
/// the resident output panel. Returns false if the path is unavailable.
bool gdn_try_qwen4_norm(float* state, const float* h, int conv_channels, const float* gate,
#else
/// Qwen4 Battlemage read-only verification. When xq_out is present, also emit the
/// standalone quantizer's Q8_1 image. Returns false if the path is unavailable.
bool gdn_try_qwen4_readonly_norm(const float* state, const float* h, int conv_channels, const float* gate,
#endif
                                 const float* beta, const float* z, const float* gamma, float eps,
#ifdef STRATA_Q4_LITE
                                 float* y, int h_k, int h_v, int n_tok, void* stream, void* xq_out,
                                 const uint8_t* output_codes = nullptr, bool wave2 = false, bool commit = false,
                                 GdnDeferredHead* records = nullptr, const int32_t* previous = nullptr,
                                 bool tiled_single = false, Qwen4GdnConv conv = {});
#else
                                 float* y, int h_k, int h_v, int n_tok, void* stream, void* xq_out);
#endif

}  // namespace strata::kernels
