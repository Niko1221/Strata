#pragma once
// engine/src/glimmer/glimmer_suffix.hpp
// Opt-in lossless SuffixDrafter (4-gram+ history lookup) + exact SplitMix64
// Exponential-Race helper (Zero Entropy Speculation, arXiv:2612.25280 Eq. 2-3)
// for Muse-Glimmer DFlash-2 speculative decoding.
//
// Strictly opt-in via GLIMMER_SUFFIX=1 (and GLIMMER_SPEC_MODE=ze|mze for T>0).
// Zero extra VRAM and zero extra GPU kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {

// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(0, 1) in (2^-53, 1.0).
inline double exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) noexcept {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

// Exact Exponential-Race draw over filtered probability distribution (id, p).
// Preserves target marginal distribution exactly: Pr[argmax_i ln(U_i)/p_i == j] == p_j.
inline int32_t exp_race_draw(const std::vector<std::pair<int32_t, float>>& dist,
                             uint64_t seed, uint64_t abs_pos, float* out_p = nullptr) noexcept {
    if (dist.empty()) {
        if (out_p) *out_p = 0.0f;
        return 0;
    }
    int32_t best_id = dist[0].first;
    float best_p = dist[0].second;
    double best_sc = -1e300;
    for (const auto& [id, p] : dist) {
        if (p <= 0.0f) continue;
        const double u = exp_race_u(seed, abs_pos, static_cast<uint32_t>(id));
        const double sc = std::log(u) / static_cast<double>(p);
        if (sc > best_sc) {
            best_sc = sc;
            best_id = id;
            best_p = p;
        }
    }
    if (out_p) *out_p = best_p;
    return best_id;
}

class SuffixDrafter {
public:
    static constexpr int kMinMatch = 4;
    static constexpr int kMaxOcc = 8;

    void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
        hist_.clear();
        hist_.reserve(prompt.size() + 2048);
        index_.clear();
        cursor_pos_ = -1;
        cursor_locked_ = false;
        for (int32_t t : prompt) push_one(t);
        push_one(first_tok);
    }

    // Caller invariant: pass n == accepted_n + 1 when from_suffix_hit is true (accepted_n drafts + 1 bonus token).
    void append_tokens(const int32_t* toks, int n, bool from_suffix_hit, int accepted_n) {
        if (from_suffix_hit && accepted_n >= 4 && cursor_pos_ >= 0) {
            cursor_pos_ += accepted_n + 1;
            cursor_locked_ = (cursor_pos_ + 1 < static_cast<int>(hist_.size()));
        } else {
            cursor_locked_ = false;
        }
        for (int i = 0; i < n; ++i) push_one(toks[i]);
    }

    // Propose block_size tokens: out[0] = anchor_tok, out[1..block_size-1] = suffix copy.
    // Returns true if high-confidence suffix match found (caller skips DFlash-2 draft!).
    bool try_draft(int32_t anchor_tok, int block_size, std::vector<int32_t>& out) {
        if (block_size <= 0) {
            out.clear();
            return false;
        }
        const int need_cont = block_size - 1;
        const int n = static_cast<int>(hist_.size());
        if (n < kMinMatch + 1) return false;
        // Try locked cursor first (O(1) continuation across multi-block code/JSON edits).
        if (cursor_locked_ && cursor_pos_ >= 0 && cursor_pos_ + need_cont < n &&
            hist_[cursor_pos_] == anchor_tok) {
            out.resize(block_size);
            out[0] = anchor_tok;
            for (int i = 1; i < block_size; ++i) out[i] = hist_[cursor_pos_ + i];
            return true;
        }
        // Hash lookup on last 4 tokens ending at hist_[n-1] (which equals anchor_tok).
        const uint64_t key = gram4_key(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1]);
        auto it = index_.find(key);
        if (it == index_.end()) return false;

        int best_end = -1;
        int best_len = 0;
        const auto& occs = it->second;
        for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
            const int end_p = occs[idx]; // index of hist_[n-1] match
            if (end_p >= n - 1) continue;
            if (end_p + need_cont >= n) continue; // not enough continuation tokens yet
            // Avoid copying the exact trivial loop of length < 16 where end_p overlaps live tail.
            if (n - 1 - end_p < kMinMatch) continue;
            // Extend match backwards to prefer the longest-context match!
            int mlen = 0;
            while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hist_[end_p - mlen] == hist_[n - 1 - mlen]) {
                ++mlen;
            }
            if (mlen > best_len) {
                best_len = mlen;
                best_end = end_p;
            }
        }
        if (best_end < 0 || best_len < kMinMatch) return false;
        cursor_pos_ = best_end;
        out.resize(block_size);
        out[0] = anchor_tok;
        for (int i = 1; i < block_size; ++i) out[i] = hist_[best_end + i];
        return true;
    }

private:
    static uint64_t gram4_key(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
        return h ^ (h >> 32);
    }

    void push_one(int32_t t) {
        const int pos = static_cast<int>(hist_.size());
        hist_.push_back(t);
        if (pos >= 3) {
            const uint64_t key = gram4_key(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            auto& v = index_[key];
            if (static_cast<int>(v.size()) >= kMaxOcc) v.erase(v.begin());
            v.push_back(pos);
        }
    }

    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, std::vector<int>> index_;
    int cursor_pos_ = -1;
    bool cursor_locked_ = false;
};

} // namespace strata::glimmer
