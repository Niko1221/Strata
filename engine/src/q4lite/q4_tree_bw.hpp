// src/q4lite/q4_tree_bw.hpp - Blackwell sm_120 GPU SuffixIndex / PLD + 16-Node Confidence-Fork Tree Verifier.
//
// Provides:
//   1. BwGpuSuffixIndex: Lock-free device-resident 65,536-bucket rolling 2/3-gram suffix hash table
//      with device-resident d_ring_len for 100% CUDA-Graph capturable zero-sync PLD up to N <= 16.
//   2. BwSpecTree16 / BwTree16Dev: 16-node Blackwell Hybrid Tree
//      (Slot 0 = anchor, Slots 1..7 = DFlash2/MTP chain, Slots 8..11 = runner-up confidence forks,
//       Slots 12..15 = GPU SuffixIndex/PLD graft, OR 2-block chained DFlash2 K=14..15)
//      with 100% GPU-resident tree build, longest-path greedy accept, GDN SMEM-checkpoint scheduling,
//      and winning-path tap compaction (100% bit-identical to target T=1!).
#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <vector>

namespace strata::q4lite::gpu {

struct BwGpuSuffixIndex {
    static constexpr int kBuckets          = 65536;
    static constexpr int kMask             = kBuckets - 1;
    static constexpr int kWays             = 8;
    static constexpr int kWays2            = 4;
    static constexpr int kWays6            = 4;
    static constexpr int kWays10           = 4;
    static constexpr int kWays16           = 4;
    static constexpr int kMaxDraft         = 63;
    static constexpr int kMaxCtxScore      = 32;
    static constexpr int kMaxCtxScoreR9700 = 64;

    int32_t*  d_ring        = nullptr;  // [ring_cap] rolling token history on device
    int32_t*  d_table       = nullptr;  // [kBuckets * kWays] 8-way ring positions for 3-gram hash (-1 = empty)
    uint32_t* d_cnt3        = nullptr;  // [kBuckets] write counters for 8-way 3-gram buckets
    int32_t*  d_table2      = nullptr;  // [kBuckets * kWays2] 4-way ring positions for 2-gram hash (-1 = empty)
    uint32_t* d_cnt2        = nullptr;  // [kBuckets] write counters for 4-way 2-gram buckets
    int32_t*  d_table6      = nullptr;  // [kBuckets * kWays6] 4-way ring positions for 6-gram hash (collision-free at 20K-128K ctx!)
    uint32_t* d_cnt6        = nullptr;  // [kBuckets] write counters for 4-way 6-gram buckets
    int32_t*  d_table10     = nullptr;  // [kBuckets * kWays10] R9700-only 10-gram recency table (null unless STRATA_R9700_Q4=1)
    uint32_t* d_cnt10       = nullptr;  // [kBuckets] write counters for 10-gram buckets
    int32_t*  d_table16     = nullptr;  // [kBuckets * kWays16] R9700-only 16-gram recency table (null unless STRATA_R9700_Q4=1)
    uint32_t* d_cnt16       = nullptr;  // [kBuckets] write counters for 16-gram buckets
    int32_t*  d_out_toks    = nullptr;  // [64] proposed draft tokens
    int32_t*  d_out_len     = nullptr;  // [1] proposed draft length (0..63)
    int32_t*  d_out_ctx_len = nullptr;  // [1] exact matched trailing context length (0, 2..64)
    int32_t*  d_ring_len    = nullptr;  // [1] device-resident ring_len (single source of truth!)
    int32_t*  d_stage       = nullptr;  // [64] staging buffer for dynamic host ingest
    int ring_cap = 0;
    int ring_len = 0;
    bool r9700_multi_order = false;

    bool init(int max_ctx, cudaStream_t s);
    void reset(cudaStream_t s);
    void destroy();

    // Append `n` committed tokens (host or device) into the GPU rolling suffix table.
    // Note: use ingest_host for bulk prefill after reset(); use ingest_host_dyn (n <= 64) after any ingest_dev_keep!
    void ingest_host(const int32_t* h_toks, int n, cudaStream_t s);
    void ingest_host_dyn(const int32_t* h_toks, int n, cudaStream_t s);
    void ingest_dev(const int32_t* d_toks, int n, cudaStream_t s);

    // 100% CUDA-Graph capturable ingest of `*d_keep` (<= max_n) committed tokens from device memory (0 host syncs!).
    void ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, cudaStream_t s);

    // Propose up to `max_draft` (<= 63) continuation tokens matching the longest trailing context suffix (3..16, or 2-gram fallback).
    void propose_dev(int max_draft, cudaStream_t s);
    void propose_dev_dyn(int max_draft, cudaStream_t s);   // reads *d_ring_len on device (CUDA-Graph safe!)
    int  propose_host(int max_draft, int32_t* h_out, cudaStream_t s);
};

struct BwSpecTree16Node {
    int32_t token_id = 0;
    int32_t parent_slot = -1;
    int32_t depth = 0;
    uint16_t causal_mask = 0;
};

struct BwSpecTree16Window {
    std::array<BwSpecTree16Node, 16> nodes{};
};

// Build the 16-node Blackwell Hybrid Verify Tree (host helper).
BwSpecTree16Window bw_build_tree16(int32_t anchor_tok,
                                   const int32_t mtp_chain[7],
                                   const int32_t runner_up_forks[4],
                                   const int32_t suffix_graft[4]);

struct BwTreeVerifyOutcome {
    std::vector<int32_t> accepted_tokens;  // accepted drafts + final target bonus token
    std::vector<int32_t> winning_slots;    // exact slot path [0, s1, ...] to commit
};

// Lossless greedy tree verifier (host helper): picks the longest path matching target_argmax[u] (100% bit-exact!).
BwTreeVerifyOutcome bw_verify_tree16(const BwSpecTree16Window& win, const int32_t target_argmax[16]);

// =====================================================================================================================
// 100% GPU-Resident Tree16 State & Kernels (CUDA-Graph & Zero-Doorbell Conditional-Loop Safe!)
// =====================================================================================================================
static constexpr int kBwTreeMaxGdnSave = 8;   // max distinct branch parents in a 16-node tree (6 * 4 KiB = 24 KiB SMEM)

struct BwTree16Dev {
    int32_t*  d_tokens        = nullptr;  // [16] token ids of tree nodes 0..N-1
    int32_t*  d_parent        = nullptr;  // [16] parent[0] = -1, 0 <= parent[t] < t
    int32_t*  d_depth         = nullptr;  // [16] depth[0] = 0, depth[t] = depth[parent[t]] + 1
    uint16_t* d_causal_mask   = nullptr;  // [16] bitmask of ancestors of t (incl. t)
    int32_t*  d_anc           = nullptr;  // [16 * 16] anc[t*16 + d] = ancestor slot at depth d
    int32_t*  d_gdn_save      = nullptr;  // [16] SMEM checkpoint slot (0..5) to save GDN S after node t, or -1
    int32_t*  d_gdn_load      = nullptr;  // [16] SMEM checkpoint slot (0..5) to restore GDN S before node t, or -1
    int32_t*  d_keep          = nullptr;  // [1]  winning path length (1..N)
    int32_t*  d_win_slots     = nullptr;  // [16] winning slot indices [0, s1, ..., s_{keep-1}]
    int32_t*  d_accepted_toks = nullptr;  // [16] accepted tokens emitted this round (incl. bonus token at keep-1)
    int32_t*  d_next_anchor   = nullptr;  // [1]  target_argmax[win_slots[keep-1]]
    int32_t*  d_is_linear     = nullptr;  // [1]  1 iff win_slots[i] == i for all i < keep
    int32_t*  d_next_n        = nullptr;  // [1]  chosen tree width for next round (in [2, N_max])
    void*     arena           = nullptr;

    bool alloc();
    void destroy();
};

// Recompute d_depth, d_causal_mask, d_anc, d_gdn_save, d_gdn_load from d_parent[0..N-1] on GPU (< 0.5 us).
void bw_tree16_finalize_meta_dev(const BwTree16Dev& tr, int N, cudaStream_t s);

// Upload host tokens[N] and parent[N] into tr and finalize all device metadata (for eager / host-driven tests).
void bw_tree16_upload_host(const BwTree16Dev& tr, const int32_t* h_tokens, const int32_t* h_parent, int N, cudaStream_t s);

// Build N-node (N in [2, 16]) DFlash2 + Runner-Up Forks + GPU SuffixIndex (or 2-block chained DFlash2) tree on GPU!
// When adaptive=true and N >= 12, chooses N_eff = 8 on uncertain prose (no strong suffix & no chain)
// vs N_eff = N on high-confidence chain or strong GPU SuffixIndex match, writing N_eff into tr.d_next_n.
// chain_tok / chain_active may be nullptr when 2-block chaining is inactive.
void bw_tree16_build_df2_dev(const BwTree16Dev& tr, int N,
                             const int32_t* d_anchor,
                             const int32_t* d_df2_tok, const float* d_df2_prob,
                             const int32_t* d_df2_alt, const float* d_df2_alt_prob,
                             const int32_t* d_df2_alt2_0,
                             const int32_t* d_chain_tok, const int32_t* d_chain_active,
                             const int32_t* d_suf_tok, const int32_t* d_suf_len,
                             cudaStream_t s,
                             bool adaptive = false,
                             float draft_conf = 0.35f,
                             const int32_t* d_suf_ctx_len = nullptr);

// Build N-node (N in [2, 16]) MTP + GPU SuffixIndex hybrid tree on GPU!
void bw_tree16_build_mtp_dev(const BwTree16Dev& tr, int N,
                             const int32_t* d_anchor,
                             const int32_t* d_mtp_tok, int K_mtp,
                             const int32_t* d_suf_tok, const int32_t* d_suf_len,
                             cudaStream_t s);

// Build N-node (N in [2, 16]) R9700 Hybrid MTP + Confidence-Fork + 6-gram GPU SuffixIndex tree on GPU!
// Combines primary MTP chain, top-confidence-gap runner-up forks (d_mtp_alt), and GPU SuffixIndex graft
// (prioritizing strong long-context suffix matches on code/JSON edits). 100% HIP-Graph capturable & lossless!
void bw_tree16_build_mtp_hybrid_dev(const BwTree16Dev& tr, int N,
                                    const int32_t* d_anchor,
                                    const int32_t* d_mtp_tok, const float* d_mtp_prob,
                                    const int32_t* d_mtp_alt, int K_mtp,
                                    const int32_t* d_suf_tok, const int32_t* d_suf_len,
                                    const int32_t* d_suf_ctx_len,
                                    cudaStream_t s,
                                    const int32_t* d_fork0_cont = nullptr);

// Lossless greedy tree verification on GPU: finds exact longest path matching d_target_argmax[u].
// Writes d_keep, d_win_slots, d_accepted_toks, d_next_anchor, d_is_linear (100% bit-identical to T=1!).
void bw_tree16_accept_dev(const BwTree16Dev& tr, const int32_t* d_target_argmax, int N, cudaStream_t s);

// Compact winning rows' taps: taps_out[i][0..tap_width-1] = taps_in[win_slots[i]][0..tap_width-1] for i < *d_keep.
void bw_tree16_gather_taps_dev(const float* taps_in, const int32_t* d_win_slots, const int32_t* d_keep,
                               int max_keep, int tap_width, float* taps_out, cudaStream_t s);

}  // namespace strata::q4lite::gpu
