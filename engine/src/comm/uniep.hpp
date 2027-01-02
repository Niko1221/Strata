// src/comm/uniep.hpp - expert-parallel dispatch with one copy per destination card (intra-rank multicast), a fixed-slot
// combine whose result does not depend on the order rows arrive in, and the task order of a single-stream comm -> comp
// worker (local tokens first).  Header-only, plain C++20, no GPU header: the planner, the traffic arithmetic and the CPU
// reference of the combine; src/comm/uniep_kernels.cu holds the CUDA side.
//
// Switches (read once, all off by default; with every one unset nothing in the engine reads this file's plans):
//   STRATA_UNIEP_MULTICAST=1        a token goes at most once to each card that holds one of its routed experts, with the
//                                   bitmask of its top-k slots that card computes; the card expands it locally.
//   STRATA_UNIEP_MULTICAST_EXACT=1  the combine keeps one row per (token, slot) and sums them in slot order, as the
//                                   unsplit path does (bit-identical); unset = each card sums its own slots first and the
//                                   cards' partials are added in card order (deterministic, a different rounding order).
//   STRATA_UNIEP_COMM_COMP=1        the comm -> comp task cursor: one list of tasks per card, sends first, then compute
//                                   tiles with the tokens that never left the card (no wait) ahead of the received ones.
//
// The arithmetic: with W cards holding equal shares of the experts and K routed experts per token drawn independently,
// the expected number of distinct cards a token reaches is
//     E[X] = sum_{X=1..min(W,K)} X * C(W,X) * X! * S2(K,X) / W^K  =  W * (1 - (1 - 1/W)^K),
// so the copies fall from K to E[X]: K = 8 gives 1.992 (W = 2, -75.1%), 3.600 (W = 4, -55.0%), 5.251 (W = 8, -34.4%).
// Real routers pick K DISTINCT experts out of E (no repeats), which gives slightly more distinct cards:
//     E[X] = W * (1 - C(E - E/W, K) / C(E, K)).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::comm::uniep {

// ---------------------------------------------------------------------------------------------------------------- switches

inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}
inline bool multicast_on() {
    static const bool on = env_flag("STRATA_UNIEP_MULTICAST");
    return on;
}
inline bool multicast_exact() {
    static const bool on = env_flag("STRATA_UNIEP_MULTICAST_EXACT");
    return on;
}
inline bool comm_comp_on() {
    static const bool on = env_flag("STRATA_UNIEP_COMM_COMP");
    return on;
}

// -------------------------------------------------------------------------------------------------------------- arithmetic

/// Stirling number of the second kind S2(n, k) (exact in double for the sizes used here: n <= 64).
inline double stirling2(int n, int k) {
    if (n < 0 || k < 0) return 0.0;
    if (n == 0 && k == 0) return 1.0;
    if (n == 0 || k == 0 || k > n) return 0.0;
    std::vector<double> row((size_t) k + 1, 0.0);
    row[0] = 1.0;   // S2(0, 0)
    for (int i = 1; i <= n; ++i) {
        for (int j = std::min(i, k); j >= 1; --j) row[(size_t) j] = (double) j * row[(size_t) j] + row[(size_t) j - 1];
        row[0] = 0.0;
    }
    return row[(size_t) k];
}

inline double binom(int n, int k) {
    if (k < 0 || k > n) return 0.0;
    k = std::min(k, n - k);
    double r = 1.0;
    for (int i = 1; i <= k; ++i) r = r * (double) (n - k + i) / (double) i;
    return r;
}

/// E[distinct cards] for K independent uniform picks over W cards, by the Stirling sum (the occupancy distribution).
inline double expected_ranks_stirling(int W, int K) {
    if (W <= 0 || K <= 0) return 0.0;
    double e = 0.0, fact = 1.0;
    const double total = std::pow((double) W, (double) K);
    for (int x = 1; x <= std::min(W, K); ++x) {
        fact *= (double) x;   // x!
        e += (double) x * binom(W, x) * fact * stirling2(K, x) / total;
    }
    return e;
}
/// The same expectation in closed form (a cross-check of the Stirling sum).
inline double expected_ranks_closed(int W, int K) {
    if (W <= 0 || K <= 0) return 0.0;
    return (double) W * (1.0 - std::pow(1.0 - 1.0 / (double) W, (double) K));
}
/// K distinct experts out of n_expert, the experts split into W equal contiguous blocks (what a top-K router does).
inline double expected_ranks_distinct(int W, int K, int n_expert) {
    if (W <= 0 || K <= 0 || n_expert % W != 0) return 0.0;
    return (double) W * (1.0 - binom(n_expert - n_expert / W, K) / binom(n_expert, K));
}
/// The fraction of copies saved: 1 - E[X] / K.
inline double traffic_reduction(int W, int K) { return 1.0 - expected_ranks_stirling(W, K) / (double) K; }

// --------------------------------------------------------------------------------------------------------------- placement

/// Which card holds each expert, and its index among that card's experts.  Default: W equal contiguous blocks.
struct Placement {
    int n_expert = 0;
    int n_rank = 0;
    std::vector<int16_t> rank_of;    // [n_expert]
    std::vector<int16_t> local_of;   // [n_expert]

    static Placement blocks(int n_expert, int n_rank) {
        if (n_expert <= 0 || n_rank <= 0 || n_expert % n_rank != 0 || n_rank > 32767)
            throw std::invalid_argument("uniep::Placement::blocks: n_expert must be a positive multiple of n_rank");
        Placement p;
        p.n_expert = n_expert;
        p.n_rank = n_rank;
        p.rank_of.resize((size_t) n_expert);
        p.local_of.resize((size_t) n_expert);
        const int per = n_expert / n_rank;
        for (int e = 0; e < n_expert; ++e) {
            p.rank_of[(size_t) e] = (int16_t) (e / per);
            p.local_of[(size_t) e] = (int16_t) (e % per);
        }
        return p;
    }
};

// ---------------------------------------------------------------------------------------------------------------- dispatch

/// The bitmask holds one bit per routed slot (k <= 16).
using SlotMask = uint16_t;
inline constexpr int kMaxK = 16;

/// One card's sends: for every destination card, the tokens it gets (ascending) and the slots of each it computes.
struct DispatchPlan {
    int n_rank = 0, n_tok = 0, k = 0, src_rank = 0;
    std::vector<std::vector<int32_t>> tok;     // [dst] -> token indices, ascending
    std::vector<std::vector<SlotMask>> mask;   // [dst] -> slots of that token the destination computes
    int64_t copies_naive = 0;     // one copy per routed slot (k per token), every destination counted
    int64_t copies_dedup = 0;     // one copy per (token, distinct destination), every destination counted
    int64_t remote_naive = 0;     // the same, counting only destinations != src_rank (what crosses the link)
    int64_t remote_dedup = 0;

    double reduction() const { return copies_naive ? 1.0 - (double) copies_dedup / (double) copies_naive : 0.0; }
    double remote_reduction() const { return remote_naive ? 1.0 - (double) remote_dedup / (double) remote_naive : 0.0; }
};

/// ids: [n_tok][k] expert ids (negative = an unused slot).  Deterministic: tokens ascending per destination.
inline DispatchPlan plan_dispatch(const int32_t* ids, int n_tok, int k, const Placement& pl, int src_rank = 0) {
    if (k <= 0 || k > kMaxK) throw std::invalid_argument("uniep::plan_dispatch: k must be 1..16");
    DispatchPlan p;
    p.n_rank = pl.n_rank;
    p.n_tok = n_tok;
    p.k = k;
    p.src_rank = src_rank;
    p.tok.assign((size_t) pl.n_rank, {});
    p.mask.assign((size_t) pl.n_rank, {});
    std::vector<SlotMask> m((size_t) pl.n_rank);
    for (int t = 0; t < n_tok; ++t) {
        std::fill(m.begin(), m.end(), (SlotMask) 0);
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[(size_t) t * k + j];
            if (e < 0) continue;
            if (e >= pl.n_expert) throw std::out_of_range("uniep::plan_dispatch: expert id out of range");
            const int r = pl.rank_of[(size_t) e];
            m[(size_t) r] = (SlotMask) (m[(size_t) r] | (SlotMask) (1u << j));
            ++p.copies_naive;
            if (r != src_rank) ++p.remote_naive;
        }
        for (int r = 0; r < pl.n_rank; ++r) {
            if (m[(size_t) r] == 0) continue;
            p.tok[(size_t) r].push_back(t);
            p.mask[(size_t) r].push_back(m[(size_t) r]);
            ++p.copies_dedup;
            if (r != src_rank) ++p.remote_dedup;
        }
    }
    return p;
}

/// Bytes of one quantized activation row as the kernels send it: per 32 values 32 int8 + one fp32 scale, plus the slot
/// mask and the token index (both 4-byte aligned).
inline int64_t q8_row_bytes(int n_embd) { return (int64_t) (n_embd / 32) * 36; }
inline int64_t send_bytes_dedup(const DispatchPlan& p, int n_embd, bool remote_only) {
    const int64_t c = remote_only ? p.remote_dedup : p.copies_dedup;
    return c * (q8_row_bytes(n_embd) + 8);
}
inline int64_t send_bytes_naive(const DispatchPlan& p, int n_embd, bool remote_only) {
    const int64_t c = remote_only ? p.remote_naive : p.copies_naive;
    return c * (q8_row_bytes(n_embd) + 8);
}

// ------------------------------------------------------------------------------------------------------- combine reference

/// The exact combine: y[t] = sum_{j = 0..k-1} w[t][j] * rows[t][j] in slot order, each slot's row in its fixed place
/// ([n_tok][k][n_embd]), whatever card made it and whenever it arrived.  Unused slots (id < 0) add nothing.  Every step is
/// one fused multiply-add (std::fma here, __fmaf_rn in the kernels), so the CPU reference and the GPU agree bit for bit.
inline void combine_fixed_slot(const float* rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd,
                               float* y) {
    for (int t = 0; t < n_tok; ++t) {
        float* yt = y + (size_t) t * n_embd;
        for (int h = 0; h < n_embd; ++h) yt[h] = 0.0f;
        for (int j = 0; j < k; ++j) {
            if (ids[(size_t) t * k + j] < 0) continue;
            const float wj = w[(size_t) t * k + j];
            const float* r = rows + ((size_t) t * k + j) * n_embd;
            for (int h = 0; h < n_embd; ++h) yt[h] = std::fma(wj, r[h], yt[h]);
        }
    }
}

/// The multicast combine: every card sums ITS slots of a token in slot order into one partial row ([n_rank][n_tok][n_embd],
/// zero where the card had none), then the partials are added in card order.  Deterministic; equal to the exact combine
/// only up to float rounding (a different order of the same sums).
inline void rank_partials(const float* rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd,
                          const Placement& pl, float* partial) {
    std::memset(partial, 0, sizeof(float) * (size_t) pl.n_rank * n_tok * n_embd);
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[(size_t) t * k + j];
            if (e < 0) continue;
            const int r = pl.rank_of[(size_t) e];
            float* pt = partial + ((size_t) r * n_tok + t) * n_embd;
            const float wj = w[(size_t) t * k + j];
            const float* row = rows + ((size_t) t * k + j) * n_embd;
            for (int h = 0; h < n_embd; ++h) pt[h] = std::fma(wj, row[h], pt[h]);
        }
}
inline void combine_rank_order(const float* partial, int n_rank, int n_tok, int n_embd, float* y) {
    for (int t = 0; t < n_tok; ++t) {
        float* yt = y + (size_t) t * n_embd;
        for (int h = 0; h < n_embd; ++h) yt[h] = 0.0f;
        for (int r = 0; r < n_rank; ++r) {
            const float* pt = partial + ((size_t) r * n_tok + t) * n_embd;
            for (int h = 0; h < n_embd; ++h) yt[h] += pt[h];
        }
    }
}

// ------------------------------------------------------------------------------------------------------ comm -> comp tasks

/// One task of a card's single-stream worker list.  Sends come first (they feed the other cards); then the compute tiles,
/// E0 first: the tiles of tokens that started on this card (ready at once), then the received ones in source-card order,
/// so a worker that takes the next index from the cursor never waits on a tile whose data cannot have arrived yet.
struct Task {
    enum Kind : uint8_t { kSend = 0, kComputeLocal = 1, kComputeRemote = 2 };
    Kind kind = kSend;
    int16_t peer = 0;        // kSend: destination card; kComputeRemote: the card the rows came from
    int32_t first = 0;       // first row of the tile in that card's list
    int32_t rows = 0;        // rows in the tile
};

/// The task list for card `me` given every card's dispatch plan (plans[src] is card src's sends).  tile = rows per task.
inline std::vector<Task> task_order(const std::vector<DispatchPlan>& plans, int me, int tile) {
    if (tile <= 0) throw std::invalid_argument("uniep::task_order: tile must be positive");
    std::vector<Task> out;
    const DispatchPlan& mine = plans[(size_t) me];
    for (int d = 0; d < mine.n_rank; ++d) {   // the sends: remote destinations, card order
        if (d == me) continue;
        const int n = (int) mine.tok[(size_t) d].size();
        for (int f = 0; f < n; f += tile) out.push_back({Task::kSend, (int16_t) d, f, std::min(tile, n - f)});
    }
    {   // E0: the rows that never leave this card
        const int n = (int) mine.tok[(size_t) me].size();
        for (int f = 0; f < n; f += tile) out.push_back({Task::kComputeLocal, (int16_t) me, f, std::min(tile, n - f)});
    }
    for (int s = 0; s < (int) plans.size(); ++s) {   // then what the other cards sent, in source-card order
        if (s == me) continue;
        const int n = (int) plans[(size_t) s].tok[(size_t) me].size();
        for (int f = 0; f < n; f += tile) out.push_back({Task::kComputeRemote, (int16_t) s, f, std::min(tile, n - f)});
    }
    return out;
}

// ------------------------------------------------------------------------------------------------- the peer tier's compaction

/// The engine's peer tier (core/peer_experts) already sends each token's activation row to the peer card ONCE, whatever
/// number of its slots the peer computes - the multicast is in place there.  What it still sends is every row of the window,
/// also those with no slot on the peer.  compact_rows lists the rows that have at least one entry of `want_kind`
/// (ascending) and maps each original row to its compact index (-1 = not sent).  Returns the number of rows sent.
inline int compact_rows(const int32_t* kind, int64_t n_tok, int64_t k, int32_t want_kind, std::vector<int32_t>& sent,
                        std::vector<int32_t>& compact_of) {
    sent.clear();
    compact_of.assign((size_t) n_tok, -1);
    for (int64_t t = 0; t < n_tok; ++t) {
        bool any = false;
        for (int64_t j = 0; j < k && !any; ++j) any = kind[t * k + j] == want_kind;
        if (any) {
            compact_of[(size_t) t] = (int32_t) sent.size();
            sent.push_back((int32_t) t);
        }
    }
    return (int) sent.size();
}

}  // namespace strata::comm::uniep
