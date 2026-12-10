// src/comm/uniep_kernels.cuh - the CUDA side of src/comm/uniep.hpp: the quantized rows a card sends (once per destination
// card), the receiving card's local expansion over the token's slot mask, the fixed-slot and card-order combines, and the
// single-stream comm -> comp worker that takes its next task from one atomic cursor.  Nothing in the engine calls these
// unless STRATA_UNIEP_MULTICAST / STRATA_UNIEP_COMM_COMP is set.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace strata::comm::uniep::gpu {

/// x [n_rows][n_embd] fp32 -> q [n_rows][n_embd / 32] blocks of 32 int8 + one fp32 scale (36 bytes; amax / 127, round to
/// nearest even).  n_embd must be a multiple of 32.
void quantize_q8(const float* x, int n_rows, int n_embd, uint8_t* q, cudaStream_t s);

/// dst[i] = src[idx[i]] for n rows of row_bytes bytes (row_bytes a multiple of 4).
void gather_rows(const uint8_t* src, const int32_t* idx, int n, int64_t row_bytes, uint8_t* dst, cudaStream_t s);

/// The receiving card: n received rows (q8, row i = token tok[i] with the slot mask mask[i]).  For every slot j set in the
/// mask, expert e = ids[tok * k + j] gives a[e] * x + b[e] (fused, per element; a, b: [n_expert][n_embd]), written to its
/// fixed place slot_rows[(tok * k + j) * n_embd].  A one-copy-per-slot send is the same call with single-bit masks.
void expand_slots(const uint8_t* q, const int32_t* tok, const uint16_t* mask, int n, const int32_t* ids, int k, int n_embd,
                  const float* a, const float* b, float* slot_rows, cudaStream_t s);

/// The same expansion, but the card sums its own slots of a token in slot order, weighted (w [n_tok][k]), into
/// partial[tok * n_embd] (the card's partial row; rows of tokens it got nothing for are left as they are).
void expand_partial(const uint8_t* q, const int32_t* tok, const uint16_t* mask, int n, const int32_t* ids, const float* w,
                    int k, int n_embd, const float* a, const float* b, float* partial, cudaStream_t s);

/// y[t] = sum over j in slot order of w[t][j] * slot_rows[t][j] (fused multiply-adds; slots with id < 0 skipped).
void combine_fixed_slot(const float* slot_rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd, float* y,
                        cudaStream_t s);
/// y[t] = partial[0][t] + partial[1][t] + ... in card order (partial: [n_rank][n_tok][n_embd]).
void combine_rank_order(const float* partial, int n_rank, int n_tok, int n_embd, float* y, cudaStream_t s);
/// The baseline a fixed slot replaces: every (token, slot) row added into y with atomicAdd in whatever order the blocks run
/// (y must be zero first).  Its result can change from run to run.
void combine_atomic(const float* slot_rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd, float* y,
                    cudaStream_t s);

/// One task of the comm -> comp worker (src/comm/uniep.hpp Task, flattened for the device).
struct DevTask {
    int32_t kind;    // 0 send, 1 compute local, 2 compute remote
    int32_t peer;    // send: destination card; compute remote: the card that received the rows (its link)
    int32_t first;   // first row in the destination's list
    int32_t rows;
    int32_t flag;    // send: the flag it raises; compute remote: the flag it waits for
};

/// The single-stream comm -> comp worker of the source card (card 0) and the cards it sends to, all in one launch:
/// `n_blocks` blocks take tasks from *cursor in order.  A send copies its rows of the source's q8 rows (row = token) into
/// the destination's link buffer and raises its flag (release); a compute-local task expands rows straight from the source
/// rows; a compute-remote task waits for its flag (acquire) and expands from the link.  Every list is per card:
///   lst_tok[c], lst_mask[c]: card c's received tokens and masks (ascending tokens, the dispatch plan's lists)
///   link[c]: card c's receive buffer, row i = the q8 row of lst_tok[c][i] (unused for c = 0, which reads the source)
/// The tasks must be ordered sends first (uniep::task_order), so a waiting block always waits for a send already taken.
void comm_comp_run(const DevTask* tasks, int n_tasks, int* cursor, int* flags, const uint8_t* src_q8, int64_t row_bytes,
                   uint8_t* const* link, const int32_t* const* lst_tok, const uint16_t* const* lst_mask, const int32_t* ids,
                   int k, int n_embd, const float* a, const float* b, float* slot_rows, int n_blocks, cudaStream_t s);

}  // namespace strata::comm::uniep::gpu
