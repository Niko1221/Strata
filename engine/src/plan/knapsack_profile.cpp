// engine/src/plan/knapsack_profile.cpp - the shared MoE expert-placement knapsack and its first-load cache.
//
// THE PLANNER
// ===========
// Let e = 0..n-1 be the experts, t = 0..T-1 the tiers the caller gave, T the implicit overflow tier,
// p_e = bytes(e), h_e = hotness(e), b_t = bandwidth(t) and v_e = h_e * p_e.  Keeping e on tier t
// instead of on the slowest tier saves  v_e * (1/b_slowest - 1/b_t)  of expected transfer time
// (h_e hits per unit time, p_e bytes each); with m_t = 1/b_slowest - 1/b_t >= 0 the objective is
//
//     maximise  sum_e  v_e * m_{t(e)}     subject to   sum_{e : t(e) = t} p_e <= c_t   for every t < T
//
// (c_t is the tier's capacity after the reserve; the overflow tier is unbounded).  This is the
// owner's value = hotness x bytes / bandwidth up to the placement-independent term v_e/b_slowest,
// kept because it makes every value non-negative and the fastest tier the best.
//
// RECURRENCE (the exact search).  With the experts in the fixed density order e_0..e_{n-1}
// (hotness descending, then id, then input position) and c the residual capacities after the
// experts before k were placed:
//
//     F(k, c) = max over t in 0..T, p_{e_k} <= c_t for t < T, of
//                   v_{e_k} * m_t  +  F(k + 1, c - p_{e_k} * u_t)
//     F(n, c) = 0
//
// BOUND.  The fractional (Dantzig) relaxation of F(k, c),
//
//     U(k, c) = max  sum_{i >= k} v_{e_i} * sum_t m_t x_{i,t}
//               s.t. sum_t x_{i,t} <= 1,   sum_i p_{e_i} x_{i,t} <= c_t,   x >= 0,
//
// is an upper bound of F(k, c) because every integral assignment is a feasible fractional one.
// Its optimum is computed exactly by an exchange argument: if a byte on a slower tier has a
// higher hotness than a byte on a faster tier, swapping the two improves the value (m_fast >
// m_slow), so an optimum fills the tiers in m order with the experts in hotness order, splitting
// at most one expert per tier.  That is lp_bound(): O(n + T), no allocation.
// The search is depth-first and prunes a node when
//
//     realized + U(k, c)  <=  incumbent + eps,      eps = 1e-9 * (1 + |incumbent|)
//
// because no assignment in that subtree can then be better by more than eps.  With exact
// arithmetic the pruned subtrees provably hold nothing strictly better than the incumbent, so a
// search that closes without hitting the node budget returns the provable optimum.
//
// GREEDY + BOUND.  The first incumbent is the greedy assignment: experts in density order, each
// on the first tier (in m order) with room, else the overflow.  When the exact search is off
// (more than PlanOptions::exact_max_entries experts) or its budget runs out, the best found is
// returned with optimal = (value >= upper_bound - eps): the fractional bound certifies it or
// says it does not.
//
// MINIMUMS.  A tier's min_bytes is a floor applied before the search: the coldest experts
// (smallest v, then id) are fixed into the tier until the floor is met or nothing else fits, and
// the knapsack plans the rest against the remaining capacity.  The result is therefore optimal
// under the floors, and Placement::minimums_met says whether every floor was reached.
//
// TIE-BREAK (deterministic).  Every order is a total order with an index as its last key:
//   experts  (hotness desc, id asc, input position asc)
//   tiers    (m desc, tier index asc), the overflow last by its m (the slowest tier by default)
//   cold fill (v asc, id asc, input position asc)
// so equal keys never leave the outcome to sort stability or pointer identity, and the floating
// sums run in one fixed order.  Equal inputs therefore give bit-equal output - which is what lets
// the profile file be byte-identical across runs.
//
// COMPLEXITY.  Greedy and the bound: O(n log n + n*T).  The exact search: O(nodes * (n + T)),
// nodes <= PlanOptions::node_budget.  The 50k-expert case takes the greedy path.
//
// THE CACHE FILE
// ==============
// Version 1, little-endian, fixed width, no padding and no timestamps (the same plan serialises to
// the same bytes).  Layout, offset: size field:
//    0: 4  magic "STRK"
//    4: 4  u32 version (1)
//    8: 4  u32 header bytes (68)
//   12: 8  u64 identity hash - FNV-1a of model_identity
//   20: 8  u64 budgets hash  - FNV-1a of the tiers and the options
//   28: 8  u64 entries hash  - FNV-1a of the entries (id, bytes, layer, hotness bits)
//   36: 4  u32 n_entries
//   40: 4  u32 n_tiers (the overflow tier is extra)
//   44: 8  u64 payload bytes
//   52: 4  u32 payload CRC-32 (IEEE)
//   56: 4  u32 flags (bit 0: optimal, bit 1: minimums met)
//   60: 8  u64 reserved (0)
//   68: .. payload:
//            f64 value
//            f64 upper bound
//            u64 tier_bytes[n_tiers + 1]
//            per expert: u32 id, i32 layer, u32 tier, i32 device, u64 bytes
// A file is used only when every header field matches the current identity, budgets and entries,
// the size is exactly what the counts imply, the checksum holds, and every entry agrees with the
// current entries.  Anything else is a note and a replan; it is never a failure.

#include "strata/plan/knapsack_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::plan {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kFileMagic = 0x4B525453u;  // "STRK" read as little-endian bytes
constexpr uint32_t kFileVersion = 1;
constexpr uint32_t kHeaderBytes = 68;
constexpr uint32_t kFlagOptimal = 1u;
constexpr uint32_t kFlagMinimums = 2u;
constexpr uint64_t kFnvBasis = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
constexpr double kEps = 1e-9;

uint64_t fnv_bytes(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= kFnvPrime;
    }
    return h;
}

uint64_t fnv_u32(uint64_t h, uint32_t v) {
    uint8_t b[4];
    for (int i = 0; i < 4; ++i) b[i] = (uint8_t) (v >> (8 * i));
    return fnv_bytes(h, b, 4);
}

uint64_t fnv_u64(uint64_t h, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t) (v >> (8 * i));
    return fnv_bytes(h, b, 8);
}

uint64_t fnv_f64(uint64_t h, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    return fnv_u64(h, bits);
}

// ---- the normalised inputs -------------------------------------------------

struct Normalised {
    std::vector<double> hot;           // per entry, invalid weights counted as 0
    std::vector<double> m_by_tier;     // T + 1: 1 / bandwidth, the overflow last
    std::vector<uint64_t> capacity;    // T: after the reserve
    std::vector<uint32_t> speed_order;  // T + 1 tier indices, m descending
    std::vector<std::string> notes;
};

Normalised normalise(const std::vector<ExpertEntry>& entries, const std::vector<TierSpec>& tiers,
                     const PlanOptions& options) {
    Normalised nm;
    const size_t T = tiers.size();
    nm.hot.resize(entries.size());
    bool hot_fixed = false;
    for (size_t i = 0; i < entries.size(); ++i) {
        const double h = entries[i].hotness;
        const bool ok = std::isfinite(h) && h >= 0.0;
        nm.hot[i] = ok ? h : 0.0;
        if (!ok) hot_fixed = true;
    }
    if (hot_fixed) nm.notes.push_back("a hotness weight was negative or not finite: counted as 0");

    double slowest = std::numeric_limits<double>::infinity();
    for (const TierSpec& t : tiers)
        if (std::isfinite(t.bandwidth_gbps) && t.bandwidth_gbps > 0.0) slowest = std::min(slowest, t.bandwidth_gbps);
    if (!std::isfinite(slowest)) slowest = 1.0;

    nm.m_by_tier.resize(T + 1);
    bool bw_fixed = false;
    for (size_t t = 0; t < T; ++t) {
        const double b = tiers[t].bandwidth_gbps;
        const bool ok = std::isfinite(b) && b > 0.0;
        nm.m_by_tier[t] = 1.0 / (ok ? b : slowest);
        if (!ok) bw_fixed = true;
    }
    const double ob = options.overflow_bandwidth_gbps;
    nm.m_by_tier[T] = 1.0 / ((std::isfinite(ob) && ob > 0.0) ? ob : slowest);
    if (bw_fixed) nm.notes.push_back("a tier had no positive bandwidth: the slowest tier's was assumed");
    // the saved-latency multipliers: the slowest tier of the plan saves nothing, a faster one saves
    // the difference of the transfer times (see the objective in the comment above)
    const double base = std::min(slowest, 1.0 / nm.m_by_tier[T]);
    for (size_t t = 0; t <= T; ++t) nm.m_by_tier[t] = 1.0 / base - nm.m_by_tier[t];

    nm.capacity.resize(T);
    bool emptied = false;
    for (size_t t = 0; t < T; ++t) {
        nm.capacity[t] = tiers[t].capacity_bytes > options.reserve_bytes
                             ? tiers[t].capacity_bytes - options.reserve_bytes
                             : 0;
        if (tiers[t].capacity_bytes > 0 && tiers[t].capacity_bytes <= options.reserve_bytes) emptied = true;
    }
    if (emptied) nm.notes.push_back("the reserve leaves a tier no capacity");

    nm.speed_order.resize(T + 1);
    std::iota(nm.speed_order.begin(), nm.speed_order.end(), uint32_t{0});
    std::stable_sort(nm.speed_order.begin(), nm.speed_order.end(), [&](uint32_t a, uint32_t b) {
        if (nm.m_by_tier[a] != nm.m_by_tier[b]) return nm.m_by_tier[a] > nm.m_by_tier[b];
        return a < b;
    });
    return nm;
}

// ---- the planner: greedy, the fractional bound, and the exact search -------

struct Planner {
    Planner(const std::vector<ExpertEntry>& en, const Normalised& normal, size_t overflow_index)
        : entries(en), nm(normal), residual(normal.capacity), T(overflow_index) {}

    const std::vector<ExpertEntry>& entries;
    const Normalised& nm;
    std::vector<uint32_t> order;      // the experts the search still places, in density order
    std::vector<uint64_t> residual;   // T capacities, consumed and restored by the search
    size_t T = 0;

    double m_of(uint32_t t) const { return nm.m_by_tier[t]; }

    // U(k, c): the fractional optimum of order[k..] against `residual` (see the derivation above).
    double lp_bound(size_t k) const {
        const size_t n = order.size();
        if (k >= n) return 0.0;
        double val = 0.0;
        size_t i = k;
        uint64_t left = entries[order[i]].bytes;
        for (uint32_t t : nm.speed_order) {
            const bool overflow = t == T;
            uint64_t cap = overflow ? std::numeric_limits<uint64_t>::max() : residual[t];
            const double m = m_of(t);
            while (cap > 0 && i < n) {
                const uint64_t take = std::min(cap, left);
                val += (double) take * nm.hot[order[i]] * m;
                left -= take;
                if (!overflow) cap -= take;
                if (left == 0) {
                    ++i;
                    if (i < n) left = entries[order[i]].bytes;
                }
            }
            if (i >= n) break;
        }
        return val;
    }

    // The greedy incumbent: density order, first tier in m order with room, else the overflow.
    std::vector<uint32_t> greedy() const {
        std::vector<uint32_t> assign(entries.size(), (uint32_t) T);
        std::vector<uint64_t> room = residual;
        for (uint32_t e : order) {
            for (uint32_t t : nm.speed_order) {
                if (t == T) {
                    assign[e] = t;
                    break;
                }
                if (room[t] >= entries[e].bytes) {
                    assign[e] = t;
                    room[t] -= entries[e].bytes;
                    break;
                }
            }
        }
        return assign;
    }
};

// The exact depth-first search over Planner's recurrence, pruning with lp_bound().
struct ExactSearch {
    Planner& p;
    double best = 0.0;
    std::vector<uint32_t> best_assign;
    std::vector<uint32_t> cur;
    uint64_t nodes = 0;
    uint64_t budget = 0;
    bool exhausted = false;

    void dfs(size_t k, double realized) {
        if (k == p.order.size()) {
            if (realized > best) {
                best = realized;
                best_assign = cur;
            }
            return;
        }
        if (nodes >= budget) {
            exhausted = true;
            return;
        }
        ++nodes;
        if (realized + p.lp_bound(k) <= best + kEps * (1.0 + std::fabs(best))) return;
        const uint32_t e = p.order[k];
        const uint64_t bytes = p.entries[e].bytes;
        for (uint32_t t : p.nm.speed_order) {
            const bool overflow = t == p.T;
            if (!overflow && p.residual[t] < bytes) continue;
            if (!overflow) p.residual[t] -= bytes;
            cur[e] = t;
            dfs(k + 1, realized + p.nm.hot[e] * (double) bytes * p.m_of(t));
            if (!overflow) p.residual[t] += bytes;
            if (exhausted) return;
        }
    }
};

// The value of an assignment, summed in the entries' input order - the one function both the
// planner and the cache reader use, so a stored value can be checked by recomputation.
double value_of(const std::vector<ExpertEntry>& entries, const Normalised& nm,
                const std::vector<uint32_t>& assign) {
    double v = 0.0;
    for (size_t i = 0; i < entries.size(); ++i)
        v += nm.hot[i] * (double) entries[i].bytes * nm.m_by_tier[assign[i]];
    return v;
}

}  // namespace

const char* tier_kind_name(TierKind kind) {
    switch (kind) {
        case TierKind::Gpu: return "gpu";
        case TierKind::Ram: return "ram";
        case TierKind::Nvme: return "nvme";
    }
    return "?";
}

Placement plan(const std::vector<ExpertEntry>& entries, const std::vector<TierSpec>& tiers,
               const PlanOptions& options) {
    Placement out;
    const size_t n = entries.size();
    const size_t T = tiers.size();
    out.experts.resize(n);
    out.tier_bytes.assign(T + 1, 0);
    out.tier_count.assign(T + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        out.experts[i].id = entries[i].id;
        out.experts[i].layer = entries[i].layer;
        out.experts[i].bytes = entries[i].bytes;
        out.experts[i].hotness = entries[i].hotness;
        out.experts[i].tier = (int32_t) T;
        out.experts[i].device = -1;
    }

    const Normalised nm = normalise(entries, tiers, options);
    out.notes = nm.notes;

    std::vector<uint32_t> assign(n, (uint32_t) T);
    std::vector<uint64_t> used(T, 0);

    // 1) the per-tier minimum: fill each floor with the coldest experts (smallest v first), fixed.
    bool minimums_met = true;
    {
        std::vector<uint32_t> cold(n);
        std::iota(cold.begin(), cold.end(), uint32_t{0});
        std::stable_sort(cold.begin(), cold.end(), [&](uint32_t a, uint32_t b) {
            const double va = nm.hot[a] * (double) entries[a].bytes;
            const double vb = nm.hot[b] * (double) entries[b].bytes;
            if (va != vb) return va < vb;
            if (entries[a].id != entries[b].id) return entries[a].id < entries[b].id;
            return a < b;
        });
        for (size_t t = 0; t < T; ++t) {
            const uint64_t need = tiers[t].min_bytes;
            if (need == 0) continue;
            for (uint32_t e : cold) {
                if (used[t] >= need) break;
                if (assign[e] != T) continue;  // already fixed into another floor
                if (entries[e].bytes > nm.capacity[t] - used[t]) continue;
                assign[e] = (uint32_t) t;
                used[t] += entries[e].bytes;
            }
            if (used[t] < need) {
                minimums_met = false;
                out.notes.push_back("tier " + std::to_string(t) + " holds " + std::to_string(used[t]) +
                                    " B, below its " + std::to_string(need) + " B minimum");
            }
        }
    }

    // 2) the knapsack over the rest.
    Planner p(entries, nm, T);
    for (size_t t = 0; t < T; ++t) p.residual[t] -= used[t];
    p.order.reserve(n);
    for (uint32_t e = 0; e < (uint32_t) n; ++e)
        if (assign[e] == T) p.order.push_back(e);
    std::stable_sort(p.order.begin(), p.order.end(), [&](uint32_t a, uint32_t b) {
        if (nm.hot[a] != nm.hot[b]) return nm.hot[a] > nm.hot[b];
        if (entries[a].id != entries[b].id) return entries[a].id < entries[b].id;
        return a < b;
    });

    {
        const std::vector<uint32_t> knap = p.greedy();
        for (uint32_t e : p.order) assign[e] = knap[e];
    }

    const double fixed_value = value_of(entries, nm, assign);
    out.upper_bound = fixed_value + p.lp_bound(0);

    const uint64_t exact_cap = std::min<uint64_t>(options.exact_max_entries, 1024);
    if (options.exact_max_entries > 1024)
        out.notes.push_back("exact_max_entries clamped to 1024 (the search recurses once per expert)");
    bool exact_ran = false;
    bool exact_closed = false;
    if ((uint64_t) p.order.size() <= exact_cap && options.node_budget > 0) {
        ExactSearch s{p, fixed_value, assign, assign, 0, options.node_budget, false};
        s.dfs(0, fixed_value);
        assign = s.best_assign;
        exact_ran = true;
        exact_closed = !s.exhausted;
        if (s.exhausted)
            out.notes.push_back("the exact search stopped after " + std::to_string(s.nodes) +
                                " nodes; the best found placement is returned");
    }

    // 3) the table.
    double value = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ExpertPlacement& ep = out.experts[i];
        ep.tier = (int32_t) assign[i];
        ep.device = assign[i] < T ? tiers[assign[i]].device : -1;
        ep.value = nm.hot[i] * (double) entries[i].bytes * nm.m_by_tier[assign[i]];
        out.tier_bytes[assign[i]] += entries[i].bytes;
        out.tier_count[assign[i]] += 1;
        value += ep.value;
    }
    out.value = value;
    out.minimums_met = minimums_met;

    const double eps = kEps * (1.0 + std::fabs(out.upper_bound));
    out.optimal = exact_ran ? (exact_closed || out.value >= out.upper_bound - eps)
                            : out.value >= out.upper_bound - eps;
    return out;
}

// ============================================================================
// the cache
// ============================================================================

namespace {

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) (v >> (8 * i)));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) (v >> (8 * i)));
}
void put_f64(std::vector<uint8_t>& out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    put_u64(out, bits);
}

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t at = 0;
    bool u32(uint32_t& v) {
        if (at + 4 > n) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) v |= (uint32_t) p[at + (size_t) i] << (8 * i);
        at += 4;
        return true;
    }
    bool u64(uint64_t& v) {
        if (at + 8 > n) return false;
        v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t) p[at + (size_t) i] << (8 * i);
        at += 8;
        return true;
    }
    bool f64(double& v) {
        uint64_t bits = 0;
        if (!u64(bits)) return false;
        std::memcpy(&v, &bits, 8);
        return true;
    }
};

uint32_t crc32(const uint8_t* data, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

struct CacheKey {
    uint64_t identity = 0;
    uint64_t budgets = 0;
    uint64_t entries = 0;
};

uint64_t hash_budgets(const std::vector<TierSpec>& tiers, const PlanOptions& options) {
    uint64_t h = kFnvBasis;
    h = fnv_u64(h, (uint64_t) tiers.size());
    for (const TierSpec& t : tiers) {
        h = fnv_u32(h, (uint32_t) t.kind);
        h = fnv_u64(h, t.capacity_bytes);
        h = fnv_f64(h, t.bandwidth_gbps);
        h = fnv_u32(h, (uint32_t) t.device);
        h = fnv_u64(h, t.min_bytes);
        h = fnv_u64(h, (uint64_t) t.path.size());
        h = fnv_bytes(h, t.path.data(), t.path.size());
    }
    h = fnv_u64(h, options.reserve_bytes);
    h = fnv_u64(h, options.exact_max_entries);
    h = fnv_u64(h, options.node_budget);
    h = fnv_f64(h, options.overflow_bandwidth_gbps);
    return h;
}

uint64_t hash_entries(const std::vector<ExpertEntry>& entries) {
    uint64_t h = kFnvBasis;
    h = fnv_u64(h, (uint64_t) entries.size());
    for (const ExpertEntry& e : entries) {
        h = fnv_u32(h, e.id);
        h = fnv_u64(h, e.bytes);
        h = fnv_u32(h, (uint32_t) e.layer);
        h = fnv_f64(h, e.hotness);
    }
    return h;
}

CacheKey make_key(const std::string& identity, const std::vector<TierSpec>& tiers,
                  const PlanOptions& options, const std::vector<ExpertEntry>& entries) {
    CacheKey k;
    k.identity = fnv_bytes(kFnvBasis, identity.data(), identity.size());
    k.budgets = hash_budgets(tiers, options);
    k.entries = hash_entries(entries);
    return k;
}

std::vector<uint8_t> serialise(const Placement& pl, const CacheKey& key, size_t n_tiers) {
    std::vector<uint8_t> payload;
    put_f64(payload, pl.value);
    put_f64(payload, pl.upper_bound);
    for (uint64_t b : pl.tier_bytes) put_u64(payload, b);
    for (const ExpertPlacement& e : pl.experts) {
        put_u32(payload, e.id);
        put_u32(payload, (uint32_t) e.layer);
        put_u32(payload, (uint32_t) e.tier);
        put_u32(payload, (uint32_t) e.device);
        put_u64(payload, e.bytes);
    }

    std::vector<uint8_t> out;
    out.reserve((size_t) kHeaderBytes + payload.size());
    put_u32(out, kFileMagic);
    put_u32(out, kFileVersion);
    put_u32(out, kHeaderBytes);
    put_u64(out, key.identity);
    put_u64(out, key.budgets);
    put_u64(out, key.entries);
    put_u32(out, (uint32_t) pl.experts.size());
    put_u32(out, (uint32_t) n_tiers);
    put_u64(out, (uint64_t) payload.size());
    put_u32(out, crc32(payload.data(), payload.size()));
    put_u32(out, (pl.optimal ? kFlagOptimal : 0u) | (pl.minimums_met ? kFlagMinimums : 0u));
    put_u64(out, 0);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// The exact file size of a version-1 profile for these counts.
uint64_t profile_size(size_t n_entries, size_t n_tiers) {
    return (uint64_t) kHeaderBytes + 16 + 8 * ((uint64_t) n_tiers + 1) + 24 * (uint64_t) n_entries;
}

bool parse(const std::vector<uint8_t>& file, const CacheKey& key,
           const std::vector<ExpertEntry>& entries, const std::vector<TierSpec>& tiers,
           const PlanOptions& options, Placement& out, std::string& why) {
    const size_t n = entries.size();
    const size_t T = tiers.size();
    if (file.size() < kHeaderBytes) {
        why = "shorter than a header";
        return false;
    }
    Reader r{file.data(), file.size(), 0};
    uint32_t magic = 0, version = 0, header = 0, n_entries = 0, n_tiers = 0, crc = 0, flags = 0;
    uint64_t identity = 0, budgets = 0, entries_hash = 0, payload_bytes = 0, reserved = 0;
    if (!r.u32(magic) || !r.u32(version) || !r.u32(header) || !r.u64(identity) || !r.u64(budgets) ||
        !r.u64(entries_hash) || !r.u32(n_entries) || !r.u32(n_tiers) || !r.u64(payload_bytes) ||
        !r.u32(crc) || !r.u32(flags) || !r.u64(reserved)) {
        why = "shorter than a header";
        return false;
    }
    if (magic != kFileMagic) {
        why = "not a knapsack profile (magic)";
        return false;
    }
    if (version != kFileVersion) {
        why = "version " + std::to_string(version) + ", this engine reads " + std::to_string(kFileVersion);
        return false;
    }
    if (header != kHeaderBytes) {
        why = "header size " + std::to_string(header);
        return false;
    }
    if (identity != key.identity || budgets != key.budgets || entries_hash != key.entries) {
        why = "another model identity, other budgets or other entries";
        return false;
    }
    if ((size_t) n_entries != n || (size_t) n_tiers != T) {
        why = "counts " + std::to_string(n_entries) + "x" + std::to_string(n_tiers) + ", this model is " +
              std::to_string(n) + "x" + std::to_string(T);
        return false;
    }
    if (payload_bytes != (uint64_t) file.size() - (uint64_t) kHeaderBytes) {
        why = "payload size does not match the file";
        return false;
    }
    if (crc32(file.data() + kHeaderBytes, file.size() - kHeaderBytes) != crc) {
        why = "checksum mismatch";
        return false;
    }

    Placement pl;
    pl.experts.resize(n);
    pl.tier_bytes.assign(T + 1, 0);
    pl.tier_count.assign(T + 1, 0);
    if (!r.f64(pl.value) || !r.f64(pl.upper_bound)) {
        why = "payload truncated";
        return false;
    }
    for (size_t t = 0; t <= T; ++t)
        if (!r.u64(pl.tier_bytes[t])) {
            why = "payload truncated";
            return false;
        }
    for (size_t i = 0; i < n; ++i) {
        uint32_t id = 0, layer = 0, tier = 0, device = 0;
        uint64_t bytes = 0;
        if (!r.u32(id) || !r.u32(layer) || !r.u32(tier) || !r.u32(device) || !r.u64(bytes)) {
            why = "payload truncated";
            return false;
        }
        if (id != entries[i].id || (int32_t) layer != entries[i].layer || bytes != entries[i].bytes) {
            why = "entry " + std::to_string(i) + " does not match the model";
            return false;
        }
        if (tier > T) {
            why = "entry " + std::to_string(i) + " names tier " + std::to_string(tier);
            return false;
        }
        ExpertPlacement& ep = pl.experts[i];
        ep.id = id;
        ep.layer = (int32_t) layer;
        ep.tier = (int32_t) tier;
        ep.device = (int32_t) device;
        ep.bytes = bytes;
        ep.hotness = entries[i].hotness;
        pl.tier_count[tier] += 1;
    }
    if (r.at != r.n) {
        why = "trailing bytes";
        return false;
    }

    // the placement must agree with itself: the per-tier sums, each tier's device, the value
    const Normalised nm = normalise(entries, tiers, options);
    std::vector<uint32_t> assign(n);
    std::vector<uint64_t> sum(T + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        assign[i] = (uint32_t) pl.experts[i].tier;
        sum[assign[i]] += pl.experts[i].bytes;
        pl.experts[i].value = nm.hot[i] * (double) entries[i].bytes * nm.m_by_tier[assign[i]];
        const int32_t want = pl.experts[i].tier < (int32_t) T ? tiers[(size_t) pl.experts[i].tier].device : -1;
        if (pl.experts[i].device != want) {
            why = "entry " + std::to_string(i) + " names device " + std::to_string(pl.experts[i].device);
            return false;
        }
    }
    if (sum != pl.tier_bytes) {
        why = "the per-tier byte sums disagree with the table";
        return false;
    }
    const double recomputed = value_of(entries, nm, assign);
    if (std::fabs(recomputed - pl.value) > kEps * (1.0 + std::fabs(recomputed))) {
        why = "the stored value disagrees with the table";
        return false;
    }
    pl.value = recomputed;

    out = std::move(pl);
    out.optimal = (flags & kFlagOptimal) != 0;
    out.minimums_met = (flags & kFlagMinimums) != 0;
    out.notes.push_back("knapsack profile read (no replan)");
    return true;
}

bool read_profile(const fs::path& path, const CacheKey& key, const std::vector<ExpertEntry>& entries,
                  const std::vector<TierSpec>& tiers, const PlanOptions& options, Placement& out,
                  std::string& why) {
    std::error_code ec;
    const uintmax_t size = fs::file_size(path, ec);
    if (ec) {
        why = "cannot size it: " + ec.message();
        return false;
    }
    const uint64_t want = profile_size(entries.size(), tiers.size());
    if ((uint64_t) size != want) {
        why = "size " + std::to_string((uint64_t) size) + " B, expected " + std::to_string(want) + " B";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        why = "cannot open it";
        return false;
    }
    std::vector<uint8_t> bytes((size_t) want);
    f.read(reinterpret_cast<char*>(bytes.data()), (std::streamsize) bytes.size());
    if ((size_t) f.gcount() != bytes.size()) {
        why = "short read";
        return false;
    }
    return parse(bytes, key, entries, tiers, options, out, why);
}

std::FILE* open_for_write(const fs::path& path) {
#if defined(_WIN32)
    return _wfopen(path.wstring().c_str(), L"wb");
#else
    return std::fopen(path.string().c_str(), "wb");
#endif
}

bool write_profile(const fs::path& path, const std::vector<uint8_t>& bytes, std::string& err) {
    // The temporary name carries the process id, so two first loads of the same model cannot tear
    // each other's file; the rename below is the only step that publishes it.
    long pid = 0;
#if defined(_WIN32)
    pid = (long) _getpid();
#else
    pid = (long) ::getpid();
#endif
    fs::path tmp = path;
    tmp += ".tmp." + std::to_string(pid);
    std::FILE* f = open_for_write(tmp);
    if (f == nullptr) {
        err = "cannot create " + tmp.string();
        return false;
    }
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    ok = (std::fflush(f) == 0) && ok;
#if defined(_WIN32)
    ok = (_commit(_fileno(f)) == 0) && ok;   // the bytes are on the disk before the rename
#else
    ok = (::fsync(fileno(f)) == 0) && ok;
#endif
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) fs::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::error_code rm;
        fs::remove(tmp, rm);
        err = "cannot write " + path.string();
        return false;
    }
    return true;
}

bool refresh_requested() {
    const char* v = std::getenv(kKnapsackRefreshEnv);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

}  // namespace

CacheLoad load_or_plan(const std::string& model_dir, const std::string& model_identity,
                       const std::vector<TierSpec>& tiers, const std::vector<ExpertEntry>& entries,
                       const PlanOptions& options) {
    CacheLoad r;
    const CacheKey key = make_key(model_identity, tiers, options, entries);
    const bool refresh = refresh_requested();
    fs::path path;
    if (!model_dir.empty()) path = fs::path(model_dir) / kKnapsackProfileFile;
    const bool have_path = !path.empty();

    if (have_path && !refresh) {
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            std::string why;
            if (read_profile(path, key, entries, tiers, options, r.placement, why)) {
                r.from_cache = true;
                r.note = "knapsack profile read: " + path.string();
                return r;
            }
            r.note = "knapsack profile ignored (" + why + "); replanned";
        }
    } else if (have_path) {
        r.refreshed = true;
        r.note = std::string(kKnapsackRefreshEnv) + "=1: replanned";
    }

    r.placement = plan(entries, tiers, options);
    if (have_path) {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        std::string err;
        if (write_profile(path, serialise(r.placement, key, tiers.size()), err)) {
            r.saved = true;
            r.note += (r.note.empty() ? "" : "; ") + std::string("knapsack profile saved: ") + path.string();
        } else {
            r.note += (r.note.empty() ? "" : "; ") + std::string("knapsack profile not saved: ") + err;
        }
    }
    return r;
}

}  // namespace strata::plan
