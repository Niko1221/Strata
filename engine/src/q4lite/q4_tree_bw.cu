// src/q4lite/q4_tree_bw.cu - Blackwell sm_120 GPU SuffixIndex / PLD + 16-Node Hybrid Tree Verifier.
#include "q4_tree_bw.hpp"

#include <algorithm>
#include <cstring>

namespace strata::q4lite::gpu {
namespace {

__device__ __forceinline__ uint32_t hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(c) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__device__ __forceinline__ uint32_t hash2(int32_t a, int32_t b) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__global__ void k_suffix_ingest(int32_t* __restrict__ ring, int ring_cap, int prev_len,
                                const int32_t* __restrict__ toks, int n,
                                int32_t* __restrict__ tab3, int32_t* __restrict__ tab2) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int pos = prev_len + i;
        if (pos < ring_cap) ring[pos] = toks[i];
    }
}

__global__ void k_suffix_index(const int32_t* __restrict__ ring, int ring_cap, int prev_len, int n,
                               int32_t* __restrict__ tab3, int32_t* __restrict__ tab2) {
    // Index newly completed 2-grams and 3-grams ending at pos in [prev_len, prev_len + n)
    // Note: keep at least 1 token ahead for continuation, so update positions [prev_len - 1, prev_len + n - 2]
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int pos = prev_len + i;
    if (i >= n || pos >= ring_cap) return;
    if (pos >= 2) {
        const uint32_t h3 = hash3(ring[pos - 2], ring[pos - 1], ring[pos]);
        tab3[h3] = pos;
    }
    if (pos >= 1) {
        const uint32_t h2 = hash2(ring[pos - 1], ring[pos]);
        tab2[h2] = pos;
    }
}

__global__ void k_suffix_propose(const int32_t* __restrict__ ring, int ring_len,
                                 const int32_t* __restrict__ tab3, const int32_t* __restrict__ tab2,
                                 int max_draft, int32_t* __restrict__ out_toks, int32_t* __restrict__ out_len) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int found_pos = -1;
    if (ring_len >= 4) {
        const int32_t a = ring[ring_len - 3];
        const int32_t b = ring[ring_len - 2];
        const int32_t c = ring[ring_len - 1];
        const int p = tab3[hash3(a, b, c)];
        if (p >= 2 && p < ring_len - 1 && ring[p - 2] == a && ring[p - 1] == b && ring[p] == c) {
            found_pos = p;
        }
    }
    if (found_pos < 0 && ring_len >= 3) {
        const int32_t b = ring[ring_len - 2];
        const int32_t c = ring[ring_len - 1];
        const int p = tab2[hash2(b, c)];
        if (p >= 1 && p < ring_len - 1 && ring[p - 1] == b && ring[p] == c) {
            found_pos = p;
        }
    }
    if (found_pos < 0) {
        *out_len = 0;
        return;
    }
    int k = 0;
    const int lim = min(max_draft, min(BwGpuSuffixIndex::kMaxDraft, (ring_len - 1) - found_pos));
    for (; k < lim; ++k) {
        out_toks[k] = ring[found_pos + 1 + k];
    }
    *out_len = k;
}

}  // namespace

bool BwGpuSuffixIndex::init(int max_ctx, cudaStream_t s) {
    destroy();
    ring_cap = std::max(4096, max_ctx);
    ring_len = 0;
    const bool ok =
        cudaMalloc(&d_ring, static_cast<size_t>(ring_cap) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_table, static_cast<size_t>(kBuckets) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_table2, static_cast<size_t>(kBuckets) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_out_toks, 16 * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_out_len, sizeof(int32_t)) == cudaSuccess;
    if (!ok) {
        (void)cudaGetLastError();
        destroy();
        return false;
    }
    reset(s);
    return true;
}

void BwGpuSuffixIndex::reset(cudaStream_t s) {
    ring_len = 0;
    if (d_table)  cudaMemsetAsync(d_table,  0xFF, static_cast<size_t>(kBuckets) * sizeof(int32_t), s);
    if (d_table2) cudaMemsetAsync(d_table2, 0xFF, static_cast<size_t>(kBuckets) * sizeof(int32_t), s);
    if (d_out_len) cudaMemsetAsync(d_out_len, 0, sizeof(int32_t), s);
}

void BwGpuSuffixIndex::destroy() {
    if (d_ring) cudaFree(d_ring);
    if (d_table) cudaFree(d_table);
    if (d_table2) cudaFree(d_table2);
    if (d_out_toks) cudaFree(d_out_toks);
    if (d_out_len) cudaFree(d_out_len);
    d_ring = d_table = d_table2 = d_out_toks = d_out_len = nullptr;
    ring_cap = ring_len = 0;
}

void BwGpuSuffixIndex::ingest_host(const int32_t* h_toks, int n, cudaStream_t s) {
    if (!d_ring || !h_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    cudaMemcpyAsync(d_ring + ring_len, h_toks, static_cast<size_t>(avail) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    // Index all newly arrived tokens except the very last one (which has no continuation yet)
    const int idx_n = std::max(0, avail - 1);
    if (idx_n > 0) {
        k_suffix_index<<<static_cast<unsigned>((idx_n + 255) / 256), 256, 0, s>>>(d_ring, ring_cap, ring_len, idx_n, d_table, d_table2);
    }
    // Also index the previous tail token now that its continuation arrived
    if (ring_len > 0) {
        k_suffix_index<<<1, 32, 0, s>>>(d_ring, ring_cap, ring_len - 1, 1, d_table, d_table2);
    }
    ring_len += avail;
}

void BwGpuSuffixIndex::ingest_dev(const int32_t* d_toks, int n, cudaStream_t s) {
    if (!d_ring || !d_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    k_suffix_ingest<<<static_cast<unsigned>((avail + 255) / 256), 256, 0, s>>>(d_ring, ring_cap, ring_len, d_toks, avail, d_table, d_table2);
    const int idx_n = std::max(0, avail - 1);
    if (idx_n > 0) {
        k_suffix_index<<<static_cast<unsigned>((idx_n + 255) / 256), 256, 0, s>>>(d_ring, ring_cap, ring_len, idx_n, d_table, d_table2);
    }
    if (ring_len > 0) {
        k_suffix_index<<<1, 32, 0, s>>>(d_ring, ring_cap, ring_len - 1, 1, d_table, d_table2);
    }
    ring_len += avail;
}

void BwGpuSuffixIndex::propose_dev(int max_draft, cudaStream_t s) {
    if (!d_ring) return;
    k_suffix_propose<<<1, 32, 0, s>>>(d_ring, ring_len, d_table, d_table2, max_draft, d_out_toks, d_out_len);
}

int BwGpuSuffixIndex::propose_host(int max_draft, int32_t* h_out, cudaStream_t s) {
    if (!d_ring || !h_out || max_draft <= 0) return 0;
    propose_dev(max_draft, s);
    int32_t len = 0;
    int32_t tmp[16] = {};
    cudaMemcpyAsync(&len, d_out_len, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(tmp, d_out_toks, static_cast<size_t>(std::min(max_draft, kMaxDraft)) * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    len = std::max(0, std::min(len, std::min(max_draft, kMaxDraft)));
    if (len > 0) std::memcpy(h_out, tmp, static_cast<size_t>(len) * sizeof(int32_t));
    return len;
}

BwSpecTree16Window bw_build_tree16(int32_t anchor_tok,
                                   const int32_t mtp_chain[7],
                                   const int32_t runner_up_forks[4],
                                   const int32_t suffix_graft[4]) {
    static constexpr int32_t kParents[16] = {
        -1, 0, 1, 2, 3, 4, 5, 6,   // 0: anchor; 1..7: primary MTP chain
         0, 8, 1, 2,                // 8..11: runner-up confidence forks
         0, 12, 13, 14              // 12..15: GPU SuffixIndex / PLD graft
    };
    int32_t toks[16];
    toks[0] = anchor_tok;
    for (int i = 0; i < 7; ++i) toks[1 + i] = mtp_chain[i];
    for (int i = 0; i < 4; ++i) toks[8 + i] = runner_up_forks[i];
    for (int i = 0; i < 4; ++i) toks[12 + i] = suffix_graft[i];

    BwSpecTree16Window win{};
    for (int s = 0; s < 16; ++s) {
        BwSpecTree16Node& nd = win.nodes[static_cast<size_t>(s)];
        nd.token_id = toks[s];
        nd.parent_slot = kParents[s];
        uint16_t mask = 0;
        int depth = -1;
        for (int cur = s; cur >= 0; cur = kParents[cur]) {
            mask |= static_cast<uint16_t>(1u << cur);
            ++depth;
        }
        nd.depth = depth;
        nd.causal_mask = mask;
    }
    return win;
}

BwTreeVerifyOutcome bw_verify_tree16(const BwSpecTree16Window& win, const int32_t target_argmax[16]) {
    auto best_from = [&](auto& self, int u) -> BwTreeVerifyOutcome {
        const int32_t want = target_argmax[u];
        BwTreeVerifyOutcome best{{want}, {u}};
        for (int v = u + 1; v < 16; ++v) {
            if (win.nodes[static_cast<size_t>(v)].parent_slot == u &&
                win.nodes[static_cast<size_t>(v)].token_id == want) {
                BwTreeVerifyOutcome sub = self(self, v);
                if (1 + sub.winning_slots.size() > best.winning_slots.size()) {
                    best.accepted_tokens.clear();
                    best.winning_slots.clear();
                    best.accepted_tokens.push_back(want);
                    best.winning_slots.push_back(u);
                    best.accepted_tokens.insert(best.accepted_tokens.end(), sub.accepted_tokens.begin(), sub.accepted_tokens.end());
                    best.winning_slots.insert(best.winning_slots.end(), sub.winning_slots.begin(), sub.winning_slots.end());
                }
            }
        }
        return best;
    };
    return best_from(best_from, 0);
}

}  // namespace strata::q4lite::gpu
