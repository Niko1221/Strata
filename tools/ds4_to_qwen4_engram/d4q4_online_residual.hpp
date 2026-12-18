#pragma once
// Strata C++20 Online Residual-L1 Memory Overlay with Hakua-Memory Contradiction &
// False-Belief Judge Bridge (inspired by Engramer ver.0.02 residual KKT + Strata PLE).
// Zero external dependencies, allocation-free inference lookup, O(1) quarantine/supersede.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::d4q4 {

enum class BeliefState : uint8_t {
    ACTIVE = 0,
    SUPERSEDED = 1,   // Replaced by newer verified fact (preserved for false-belief audit)
    CONTRADICTED = 2, // Conflicting update detected, awaiting LLM-Judge arbitration
    QUARANTINED = 3,  // Disabled by judge or Ebbinghaus decay below threshold
};

enum class JudgeVerdict : uint8_t {
    ACCEPT_NEW = 0, // Supersede old belief, activate new belief
    KEEP_OLD = 1,   // Reject new candidate as false belief, restore old belief
    QUARANTINE = 2, // Ambiguous contradiction: disable suffix until resolved
};

struct SuffixKey {
    uint64_t hash = 0;
    uint8_t order = 0;
    bool operator==(const SuffixKey& o) const noexcept { return hash == o.hash && order == o.order; }
};

struct SuffixKeyHash {
    size_t operator()(const SuffixKey& k) const noexcept {
        uint64_t x = k.hash ^ (uint64_t(k.order) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

struct SparseLogitDelta {
    int32_t token_id = -1;
    float weight = 0.0f;
};

struct OnlineMemoryEntry {
    SuffixKey key{};
    std::vector<int32_t> suffix_tokens;
    std::vector<SparseLogitDelta> active_deltas;
    std::vector<SparseLogitDelta> pending_deltas;
    std::vector<SparseLogitDelta> superseded_deltas;
    BeliefState state = BeliefState::ACTIVE;
    uint64_t provenance_id = 0;
    uint64_t pending_provenance_id = 0;
    float ebbinghaus_strength = 1.0f;
    float confidence = 1.0f;
    int32_t primary_token = -1;
    int32_t pending_token = -1;
};

struct ContradictionEvent {
    uint64_t suffix_hash = 0;
    uint8_t order = 0;
    int32_t old_token = -1;
    int32_t new_token = -1;
    uint64_t old_provenance_id = 0;
    uint64_t new_provenance_id = 0;
    float old_weight = 0.0f;
    float new_weight = 0.0f;
    std::string to_hakua_jsonl() const {
        std::ostringstream oss;
        oss << "{\"type\":\"engram_contradiction\""
            << ",\"suffix_hash\":" << suffix_hash
            << ",\"order\":" << int(order)
            << ",\"old_token\":" << old_token
            << ",\"new_token\":" << new_token
            << ",\"old_provenance_id\":" << old_provenance_id
            << ",\"new_provenance_id\":" << new_provenance_id
            << ",\"old_weight\":" << old_weight
            << ",\"new_weight\":" << new_weight
            << "}";
        return oss.str();
    }
};

// Exact log-space Residual-L1 KKT solver (ported from Engramer ver.0.02 residual.py).
// Given frozen base-model logits z (size V), observed target tokens & counts, and L1 penalty,
// returns sparse logit deltas w_i such that p_i = clip(a * p0_i, max(f_i - l1, 0), f_i + l1).
inline std::vector<SparseLogitDelta> solve_residual_l1_kkt(
    std::span<const float> base_logits,
    std::span<const int32_t> target_tokens,
    std::span<const float> target_counts,
    float l1 = 0.05f) {
    const size_t V = base_logits.size();
    const size_t K = target_tokens.size();
    if (V == 0 || K == 0 || K != target_counts.size()) return {};

    // Compute log-softmax normalization of base_logits in double precision
    double z_max = -std::numeric_limits<double>::infinity();
    for (float v : base_logits) z_max = std::max(z_max, double(v));
    double sum_exp = 0.0;
    for (float v : base_logits) sum_exp += std::exp(double(v) - z_max);
    const double log_z = z_max + std::log(sum_exp);

    double total_cnt = 0.0;
    for (float c : target_counts) total_cnt += double(c);
    if (total_cnt <= 0.0) return {};

    std::vector<double> z_t(K), ll(K), lu(K);
    std::vector<uint8_t> is_target(V, 0);
    double z_t_max = -std::numeric_limits<double>::infinity();
    double z_t_min = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < K; ++i) {
        const int32_t tok = target_tokens[i];
        if (tok < 0 || size_t(tok) >= V) continue;
        is_target[size_t(tok)] = 1;
        z_t[i] = double(base_logits[size_t(tok)]) - log_z;
        z_t_max = std::max(z_t_max, z_t[i]);
        z_t_min = std::min(z_t_min, z_t[i]);
        const double f = double(target_counts[i]) / total_cnt;
        const double lo_p = std::max(f - double(l1), 0.0);
        const double hi_p = f + double(l1);
        ll[i] = (lo_p > 0.0) ? std::log(lo_p) : -std::numeric_limits<double>::infinity();
        lu[i] = std::log(hi_p);
    }

    // logsumexp over all non-target tokens
    double out_max = -std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < V; ++j) {
        if (!is_target[j]) {
            const double zj = double(base_logits[j]) - log_z;
            out_max = std::max(out_max, zj);
            z_t_max = std::max(z_t_max, zj);
            z_t_min = std::min(z_t_min, zj);
        }
    }
    double out_sum = 0.0;
    if (std::isfinite(out_max)) {
        for (size_t j = 0; j < V; ++j) {
            if (!is_target[j]) out_sum += std::exp((double(base_logits[j]) - log_z) - out_max);
        }
    }
    const double outside = (out_sum > 0.0) ? (out_max + std::log(out_sum)) : -std::numeric_limits<double>::infinity();

    auto logaddexp = [](double a, double b) noexcept -> double {
        if (!std::isfinite(a)) return b;
        if (!std::isfinite(b)) return a;
        const double m = std::max(a, b);
        return m + std::log(std::exp(a - m) + std::exp(b - m));
    };

    double lo = std::min(-40.0, -40.0 - z_t_max);
    double hi = 40.0 - z_t_min;
    for (int iter = 0; iter < 64; ++iter) {
        const double mid = 0.5 * (lo + hi);
        double target_mass = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < K; ++i) {
            const double p = std::clamp(z_t[i] + mid, ll[i], lu[i]);
            target_mass = logaddexp(target_mass, p);
        }
        const double mass = logaddexp(target_mass, outside + mid);
        if (mass < 0.0) lo = mid;
        else hi = mid;
    }

    const double shift = 0.5 * (lo + hi);
    std::vector<SparseLogitDelta> out;
    out.reserve(K);
    for (size_t i = 0; i < K; ++i) {
        const double ref = z_t[i] + shift;
        double w = std::clamp(ref, ll[i], lu[i]) - ref;
        if (std::abs(w) >= 1e-10) {
            out.push_back(SparseLogitDelta{target_tokens[i], static_cast<float>(w)});
        }
    }
    return out;
}

class OnlineResidualMemory {
public:
    explicit OnlineResidualMemory(uint8_t min_order = 2, uint8_t max_order = 5, float min_ebbinghaus = 0.25f)
        : min_order_(min_order), max_order_(max_order), min_ebbinghaus_(min_ebbinghaus) {}

    static uint64_t hash_suffix(std::span<const int32_t> toks) noexcept {
        // FNV-1a 64-bit with SplitMix64 finalizer
        uint64_t h = 14695981039346656037ULL;
        for (int32_t t : toks) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
            h *= 1099511628211ULL;
        }
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h;
    }

    // Insert or update a suffix with residual KKT deltas.
    // Returns true and populates `out_contradiction` if a conflicting target token is detected.
    bool upsert_fact(
        std::span<const int32_t> suffix_tokens,
        std::span<const float> base_logits,
        int32_t target_token,
        uint64_t provenance_id,
        float l1,
        bool quarantine_on_conflict,
        ContradictionEvent* out_contradiction = nullptr) {
        if (suffix_tokens.size() < min_order_ || suffix_tokens.size() > max_order_) return false;
        const int32_t toks_arr[1] = {target_token};
        const float cnts_arr[1] = {1.0f};
        auto deltas = solve_residual_l1_kkt(base_logits, toks_arr, cnts_arr, l1);
        if (deltas.empty()) return false;

        const SuffixKey key{hash_suffix(suffix_tokens), static_cast<uint8_t>(suffix_tokens.size())};
        auto it = table_.find(key);
        if (it == table_.end()) {
            OnlineMemoryEntry e;
            e.key = key;
            e.suffix_tokens.assign(suffix_tokens.begin(), suffix_tokens.end());
            e.active_deltas = std::move(deltas);
            e.state = BeliefState::ACTIVE;
            e.provenance_id = provenance_id;
            e.primary_token = target_token;
            table_.emplace(key, std::move(e));
            return false;
        }

        auto& e = it->second;
        if (e.primary_token == target_token) {
            // Reinforce existing belief (Ebbinghaus rehearsal boost)
            e.active_deltas = std::move(deltas);
            e.provenance_id = provenance_id;
            e.ebbinghaus_strength = std::min(1.0f, e.ebbinghaus_strength + 0.25f);
            e.state = BeliefState::ACTIVE;
            return false;
        }

        // Contradiction detected! Preserve both old belief and new candidate for Hakua-Memory / LLM-Judge.
        const float old_w = e.active_deltas.empty() ? 0.0f : e.active_deltas[0].weight;
        const float new_w = deltas[0].weight;
        e.pending_deltas = std::move(deltas);
        e.pending_token = target_token;
        e.pending_provenance_id = provenance_id;
        e.state = quarantine_on_conflict ? BeliefState::CONTRADICTED : BeliefState::ACTIVE;
        if (out_contradiction) {
            *out_contradiction = ContradictionEvent{
                key.hash, key.order, e.primary_token, target_token,
                e.provenance_id, provenance_id, old_w, new_w
            };
        }
        return true;
    }

    // Apply Hakua-Memory / LLM-Judge verdict to a contradicted suffix entry.
    bool apply_judge_verdict(SuffixKey key, JudgeVerdict verdict, float new_confidence = 1.0f) {
        auto it = table_.find(key);
        if (it == table_.end()) return false;
        auto& e = it->second;
        if (verdict == JudgeVerdict::ACCEPT_NEW) {
            e.superseded_deltas = std::move(e.active_deltas);
            e.active_deltas = std::move(e.pending_deltas);
            e.primary_token = e.pending_token;
            e.provenance_id = e.pending_provenance_id;
            e.pending_token = -1;
            e.confidence = new_confidence;
            e.ebbinghaus_strength = 1.0f;
            e.state = BeliefState::ACTIVE;
        } else if (verdict == JudgeVerdict::KEEP_OLD) {
            e.pending_deltas.clear();
            e.pending_token = -1;
            e.confidence = new_confidence;
            e.state = BeliefState::ACTIVE;
        } else {
            e.state = BeliefState::QUARANTINED;
        }
        return true;
    }

    // Apply Ebbinghaus retention decay; entries falling below min_ebbinghaus_ auto-quarantine.
    size_t decay_ebbinghaus(float decay_factor) {
        size_t quarantined = 0;
        for (auto& [_, e] : table_) {
            if (e.state == BeliefState::ACTIVE) {
                e.ebbinghaus_strength *= decay_factor;
                if (e.ebbinghaus_strength < min_ebbinghaus_) {
                    e.state = BeliefState::QUARANTINED;
                    ++quarantined;
                }
            }
        }
        return quarantined;
    }

    // Allocation-free longest-suffix lookup; applies gated deltas directly into `logits_inout`.
    bool apply_longest_suffix(
        std::span<const int32_t> context_tokens,
        std::span<float> logits_inout,
        float strength = 1.0f,
        float min_confidence = 0.5f) const noexcept {
        const size_t n = context_tokens.size();
        const size_t max_o = std::min<size_t>(n, max_order_);
        for (size_t ord = max_o; ord >= min_order_; --ord) {
            const auto sub = context_tokens.subspan(n - ord, ord);
            const SuffixKey key{hash_suffix(sub), static_cast<uint8_t>(ord)};
            auto it = table_.find(key);
            if (it == table_.end()) continue;
            const auto& e = it->second;
            if (e.state != BeliefState::ACTIVE) continue;
            if (e.confidence < min_confidence || e.ebbinghaus_strength < min_ebbinghaus_) continue;
            const float scale = strength * e.confidence * e.ebbinghaus_strength;
            for (const auto& d : e.active_deltas) {
                if (d.token_id >= 0 && size_t(d.token_id) < logits_inout.size()) {
                    logits_inout[size_t(d.token_id)] += d.weight * scale;
                }
            }
            return true;
        }
        return false;
    }

    size_t size() const noexcept { return table_.size(); }

private:
    uint8_t min_order_;
    uint8_t max_order_;
    float min_ebbinghaus_;
    std::unordered_map<SuffixKey, OnlineMemoryEntry, SuffixKeyHash> table_;
};

} // namespace strata::d4q4
