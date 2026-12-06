// src/q4lite/q4_tree_bw.hpp - Blackwell sm_120 GPU SuffixIndex / PLD + 16-Node Confidence-Fork Tree Verifier.
//
// Provides:
//   1. BwGpuSuffixIndex: Lock-free device-resident 65,536-bucket rolling 2/3/4-gram suffix hash table
//      for zero-CPU-overhead prompt-lookup drafting (PLD) up to N <= 16.
//   2. BwSpecTree16: 16-node Blackwell Hybrid Tree (Slot 0 = anchor, Slots 1..7 = MTP chain,
//      Slots 8..11 = top-2 runner-up confidence forks, Slots 12..15 = GPU SuffixIndex/PLD graft)
//      with lossless longest-path greedy verification (100% bit-identical to target T=1!).
#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <vector>

namespace strata::q4lite::gpu {

struct BwGpuSuffixIndex {
    static constexpr int kBuckets = 65536;
    static constexpr int kMask    = kBuckets - 1;
    static constexpr int kMaxDraft = 15;

    // Each bucket stores [tag_u32, next_tok_0..3] packed into 5 int32s (or ring position into d_ring)
    int32_t* d_ring = nullptr;      // [ring_cap] rolling token history on device
    int32_t* d_table = nullptr;     // [kBuckets] last ring position where 3-gram hash occurred (-1 = empty)
    int32_t* d_table2 = nullptr;    // [kBuckets] last ring position where 2-gram hash occurred (-1 = empty)
    int32_t* d_out_toks = nullptr;  // [16] proposed draft tokens
    int32_t* d_out_len = nullptr;   // [1] proposed draft length (0..15)
    int ring_cap = 0;
    int ring_len = 0;

    bool init(int max_ctx, cudaStream_t s);
    void reset(cudaStream_t s);
    void destroy();

    // Append `n` committed tokens (host or device) into the GPU rolling suffix table.
    void ingest_host(const int32_t* h_toks, int n, cudaStream_t s);
    void ingest_dev(const int32_t* d_toks, int n, cudaStream_t s);

    // Propose up to `max_draft` (<= 15) continuation tokens matching the trailing 3-gram (or 2-gram fallback).
    void propose_dev(int max_draft, cudaStream_t s);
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

// Build the 16-node Blackwell Hybrid Verify Tree:
//   - Slot 0:        committed anchor token
//   - Slots 1..7:    primary MTP chain (0->1->2->3->4->5->6->7)
//   - Slots 8..11:   top-2 runner-up confidence forks (0->8->9, 1->10, 2->11)
//   - Slots 12..15:  GPU SuffixIndex / PLD graft (0->12->13->14->15)
BwSpecTree16Window bw_build_tree16(int32_t anchor_tok,
                                   const int32_t mtp_chain[7],
                                   const int32_t runner_up_forks[4],
                                   const int32_t suffix_graft[4]);

struct BwTreeVerifyOutcome {
    std::vector<int32_t> accepted_tokens;  // accepted drafts + final target bonus token
    std::vector<int32_t> winning_slots;    // exact slot path [0, s1, ...] to commit
};

// Lossless greedy tree verifier: picks the longest path matching target_argmax[u] (100% bit-exact!).
BwTreeVerifyOutcome bw_verify_tree16(const BwSpecTree16Window& win, const int32_t target_argmax[16]);

}  // namespace strata::q4lite::gpu
