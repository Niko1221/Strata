#pragma once
#include "muse_history.hpp"

#if __has_include("../../../tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h")
#include "../../../tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h"
#define STRATA_MUSE_D4Q4_AVAILABLE 1
#endif

namespace strata::muse_glimmer {
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
// DSV4.1-Flash-1214 DSE1 layers 1/14, first head at each order.
// Muse tokens are opaque IDs in a request-local index. Never index
// the DeepSeek vocabulary or its trained embedding rows with Muse IDs.
inline d4q4_dse1_lookup_t muse_dse1_rows(std::span<const int32_t> h, size_t end) {
    static int64_t mult[] = {76632096046245, 4839876093313, 35959672319349, 73987337458391,
                             67716810739261, 51510806800915, 30921347202721, 82619226485591};
    static int64_t primes[] = {16000057, 16000189, 16000339, 16000477, 16000667, 16000781};
    static int64_t offsets[] = {0, 128000880, 256002934, 0, 128004290, 256009984};
    static uint64_t recips[6];
    static const d4q4_map_t map = [] {
        d4q4_map_t m{};
        m.nl = 2;
        m.ngram = 4;
        m.heads = 1;
        m.cols = 3;
        m.pad = 2;
        m.multipliers = mult;
        m.primes = primes;
        m.offsets = offsets;
        for (size_t i=0; i<6; ++i) recips[i] = d4q4_barrett_recip_u64(primes[i]);
        m.prime_recips = recips;
        return m;
    }();
    d4q4_dse1_lookup_t result{};
    d4q4_hash_dse1_at(&map, h.data(), end, end - 1, &result);
    return result;
}
inline constexpr const char* muse_ngram_backend = "DSV4.1-1214 DSE1 via Qwen4 C bridge";
#else
// Engine-only source exports may omit the independent tools directory.
inline constexpr const char* muse_ngram_backend = "scalar suffix scan";
#endif

// Per-generation suffix index. Only previously committed tokens enter
// the chains, never unverified model proposals. Hash collisions require
// an exact token comparison, so they cannot manufacture a match.
class MuseNgramCache {
    static constexpr size_t buckets = 4096, horizon = 8192;
    std::vector<size_t> latest_, previous_;
    std::vector<size_t> latest2_, previous2_;
    size_t built_ = 2;

    static size_t key3(std::span<const int32_t> h, size_t end) {
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        const auto r = muse_dse1_rows(h, end);
        // Both three-gram heads are invariant across longer suffixes.
        // Only the bucket is compressed. Equality is checked on Muse IDs.
        return (uint64_t(r.row_ids[0][1]) ^ (uint64_t(r.row_ids[1][1]) >> 4)) & (buckets - 1);
#else
        (void)h;
        (void)end;
        return 0;
#endif
    }

    static size_t key2(std::span<const int32_t> h, size_t end) {
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        const auto r = muse_dse1_rows(h, end);
        // Both two-gram DSV4.1 DSE1 heads for shorter suffix fallback.
        return (uint64_t(r.row_ids[0][0]) ^ (uint64_t(r.row_ids[1][0]) >> 4)) & (buckets - 1);
#else
        (void)h;
        (void)end;
        return 0;
#endif
    }

    static bool allow_2gram() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_MUSE_DSE1_2GRAM");
            return v && std::strcmp(v, "1") == 0;
        }();
        return on;
    }

public:
    // Pre-populate the DSE1 suffix hash chains for the prompt tokens on a
    // background CPU thread while the GPU executes prompt prefill, hiding
    // the initial DSV4.1 n-gram indexing cost behind prefill.
    void prewarm(std::span<const int32_t> prompt) {
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        const size_t n = prompt.size();
        if (n < 4) return;
        latest_.assign(buckets, 0);
        previous_.assign(horizon, 0);
        const bool use2 = allow_2gram();
        if (use2) {
            latest2_.assign(buckets, 0);
            previous2_.assign(horizon, 0);
        }
        // Any position older than (n - horizon) is never visited by propose().
        built_ = n > horizon + 2 ? n - horizon - 1 : 2;
        while (built_ + 1 < n) {
            const size_t end = ++built_;
            auto& head = latest_[key3(prompt, end)];
            previous_[end % horizon] = head;
            head = end;
            if (use2) {
                auto& head2 = latest2_[key2(prompt, end)];
                previous2_[end % horizon] = head2;
                head2 = end;
            }
        }
#else
        (void)prompt;
#endif
    }

    bool propose(std::span<const int32_t> h, std::span<int64_t> out, size_t minimum = 3) {
        if (minimum < 2 || minimum > 32) return false;
#ifndef STRATA_MUSE_D4Q4_AVAILABLE
        return muse_history_proposal(h, out, minimum < 3 ? 3 : minimum);
#endif
        const size_t n = h.size();
        if (n < 4 || out.size() < 2) return false;
        const bool use2 = allow_2gram();
        if (latest_.empty() || n <= built_) {
            latest_.assign(buckets, 0);
            previous_.assign(horizon, 0);
            if (use2) {
                latest2_.assign(buckets, 0);
                previous2_.assign(horizon, 0);
            }
            built_ = 2;
        }
        while (built_ + 1 < n) {
            const size_t end = ++built_;
            auto& head = latest_[key3(h, end)];
            previous_[end % horizon] = head;
            head = end;
            if (use2) {
                auto& head2 = latest2_[key2(h, end)];
                previous2_[end % horizon] = head2;
                head2 = end;
            }
        }
        size_t best = minimum - 1, period = 0;
        for (size_t end = latest_[key3(h, n)]; end > best && n - end <= horizon;
             end = previous_[end % horizon]) {
            size_t match = 0;
            const size_t limit = std::min<size_t>(32, end);
            while (match < limit && h[n-1-match] == h[end-1-match]) ++match;
            if (match <= best) continue;
            best = match;
            period = n - end;
            if (best == 32) break;
        }
        if (!period && use2 && minimum <= 3 && !latest2_.empty()) {
            size_t best2 = 1;
            for (size_t end = latest2_[key2(h, n)]; end > best2 && n - end <= horizon;
                 end = previous2_[end % horizon]) {
                size_t match = 0;
                const size_t limit = std::min<size_t>(16, end);
                while (match < limit && h[n-1-match] == h[end-1-match]) ++match;
                if (match <= best2) continue;
                best2 = match;
                period = n - end;
                if (best2 >= 2) break;
            }
        }
        if (!period) return false;
        out[0] = h.back();
        for (size_t i = 1; i < out.size(); ++i) out[i] = h[n-period+(i-1)%period];
        return true;
    }
};

} // namespace strata::muse_glimmer
