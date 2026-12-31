// include/strata/kernels/draft_fuse.hpp - the MTP draft layer's small kernels joined (STRATA_DRAFT_FUSE=1, CUDA sm_90+ only).
//
// SPDX-License-Identifier: MIT
//
// One draft step of the default path is a chain of 45 kernels, most of them so small that starting them takes longer than their work.  The
// kernels here do several of these steps in one launch, with the same arithmetic in the same order, so that every value is the default's bit for
// bit (draft_attn.cu / draft_fuse.cu name the kernel each part comes from).  They are written for one geometry, the one the 35B-A3B draft layer
// has: 2048 wide, 4 streams, 16 heads of 256 on 2 K/V heads, 512 wide shared expert, 256 experts of which 8 run, Q8_0 projections, INT8 K/V.
// All of them may be launched with programmatic dependency (pdl.hpp): they read nothing a predecessor writes before their wait.
#pragma once

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kDraftFuseMaxT = 6;   ///< catch-up rows a fused round takes

/// The card runs the kernels here and their code was built for it (sm_90+), and pdl_supported().  Call it outside a capture once.
bool draft_fuse_supported();
/// STRATA_DRAFT_TRIGGER_EARLY=1: the kernels here let the next one start behind their wait and a fence; default: behind their own fenced output
int draft_trigger_early();

/// The step's inputs: for each of n_tok rows the BF16 table row of tok[t] (volatile reads: tok and the table may be mapped host memory) normalised and
/// quantized to xq_e (64 q8_1 blocks a row), R[t] (4 * 2048 floats) normalised as one row and quantized to xq_h (256 blocks a row); and up to 8
/// copies from mapped memory.  = copy_from_mapped_multi + embed_rows + 2 norm<1024> + 2 quantize.
struct DraftFront {
    const uint16_t* table = nullptr;
    size_t row_bytes = 0;
    const int32_t* tok = nullptr;
    const float* g_emb = nullptr;
    const float* g_hid = nullptr;
    const float* R = nullptr;
    void* xq_e = nullptr;
    void* xq_h = nullptr;
    int n = 2048, n_hid = 8192, n_tok = 1, n_copy = 0;
    float eps = 1e-6f;
    MappedCopy copy[8];
};
void draft_front(const DraftFront& a, void* stream);

/// R[t][s] = w_h x_h[t][s] + w_e x_e[t] for n_tok rows: both input projections (2048 x 2048, Q8_0) and the addition.
/// = native_mmvq(1 column) + native_mmvq(4 columns) + add_streams_broadcast, a token at a time.
void draft_in(const void* w_e, const void* w_h, const void* xq_e, const void* xq_h, float* R, int n_tok, void* stream);

/// Up to three Q8_0 matrices (rows of 2048, a multiple of 32 rows each) times the same n_tok (1..6) activation rows in one launch.  `one_row`: only the
/// product with activation row *row is stored, as row 0 of y.  = one native_mmvq per matrix.
struct DraftRows { const void* w = nullptr; float* y = nullptr; int n_out = 0; bool one_row = false; };
void draft_rows(const DraftRows* m, int n_m, const void* xq, const int32_t* row, int n_tok, void* stream);

/// K normalised, rotated and appended, V appended (n_tok rows of 2 heads), Q normalised and rotated (16 heads); with n_tok > 1 also row *row of
/// R and inj copied to row 0.  = norm_rope (K) + kv_append_q8_steps + norm_rope (Q) + copy_row_to_first.
struct DraftHeads {
    const float *k = nullptr, *v = nullptr, *g_k = nullptr;   ///< [n_tok][2][256]
    const float *q_full = nullptr, *g_q = nullptr;            ///< [16][512]
    float* q = nullptr;                                       ///< [16][256]
    const int32_t *pos_kv = nullptr, *pos_q = nullptr;        ///< [n_tok][16], [16]
    const int32_t* step = nullptr;                            ///< [n_tok][4]
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    const int32_t* table = nullptr;
    KvHostPools host;
    int page_size = 0, n_tok = 1;
    float eps = 1e-6f, theta_scale = 0.0f;
    RopeKernelArgs rope;
    const int32_t* mtab = nullptr;
    const int32_t* row = nullptr;
    float *R = nullptr, *inj = nullptr;
};
void draft_heads(const DraftHeads& a, void* stream);
/// The rope scaling, theta and table of a draft_heads call; false: this configuration (a float64 rope table) is not the kernel's.
bool draft_heads_rope(DraftHeads& a, const RopeScaling& scaling, int n_rot);

/// The dense attention's chunk pass for ONE query over INT8 K/V: attn_chunk_i8_fp16tc_kernel's arithmetic and partials, but at most `blocks` blocks
/// that take one chunk after another until the context ends, instead of one block for every chunk the capacity could hold.  Partials of chunks past
/// the context are not written (draft_merge_gate_q8 does not read them).
void draft_attn_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, int page_size, float* scratch,
                       int blocks, void* stream);
/// = attn_merge_v2 + native_qsa_gate_apply + native_quantize_q8_1: the 4096 gated outputs as 128 q8_1 blocks
void draft_merge_gate_q8(const float* scratch, int64_t cap, const int32_t* step, const float* q_full, void* xq, void* stream);

/// The router: 256 rows of BF16 times the FP32 activations, the 8 best with their weights, and the plan of 8 resident experts at base + id * blob.
/// = bf16_f32_mmvf<256> + route_topk_logits<256, 8> + group_resident.  mode 1: all in one cluster of 8 blocks; 2: the product as the engine's
/// kernel (done by the caller into `logits`), the rest in one warp.
void draft_route(int mode, const float* x, const uint16_t* w, const float* logits, int32_t* ids, float* weights, const uint8_t* base, int64_t blob,
                 unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok, void* stream);

/// = native_swiglu_quantize_q8_1(512) + the shared expert's scalar gate product (BF16, 2048)
void draft_shared_mid(const float* gate, const float* up, void* hq, const float* x, const uint16_t* w_gate, float* g, void* stream);
/// = native_mmvq(Q8_0, 512 -> 2048, one column) + sigmoid_scale_rows
void draft_shared_down(const void* w, const void* hq, const float* g, float* out, void* stream);

/// = mtp_greedy_select_prob(_cond) without the copy of the residual (the next fused step reads it where it is), launched with programmatic dependency
void draft_pick(const float* logits, int n_vocab, const int32_t* dvocab, int32_t* out_ids, float* out_probs, int32_t* tok_dst, int32_t* m_out, int j,
                float* m_prob, const MtpCondTail* cond, void* stream);

/// While set on this thread, qwen4_sm120_ops.cu links the draft head's two kernels into the chain (programmatic dependency).
inline bool& draft_link_scope() {
    static thread_local bool on = false;
    return on;
}

}  // namespace strata::kernels
