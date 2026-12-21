// engine/src/museglimmer/muse_prefix.hpp - prefix reuse helpers for the muse serve path: how far a new
// request shares the cached conversation (token ids plus the picture embeddings), and the checkpoint ring
// that lets a turn rewind to an earlier batch boundary and regrow from there.
//
// The interface is the one engine/tests/muse_prefix.cpp exercises (built standalone:
//   c++ -std=c++17 -O2 engine/tests/muse_prefix.cpp -o /tmp/muse-prefix && /tmp/muse-prefix).
//
// The wire format of a picture in the id stream is MUSE_IMAGE_START (200080), one -1 placeholder per
// projected embedding row, MUSE_IMAGE_END (200081).  The -1s map to floats in the embedding vector in
// stream order; `floats_per_component` says how many floats each placeholder stands for.  A picture is
// atomic for prefix reuse: its KV rows depend on the floats, so any difference inside a picture drops
// the whole picture from the shared prefix (the boundary token before its first placeholder is kept -
// it only depends on the tokens before it).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::museglimmer::prefix {

inline constexpr int32_t image_start = 200080;   // MUSE_IMAGE_START
inline constexpr int32_t image_end = 200081;     // MUSE_IMAGE_END
inline constexpr int32_t image_component = -1;   // a placeholder for one projected row

/// Whether the live cells from `oldest` on still cover the attention window of the first query at
/// position `pos`: that query reads [pos + 1 - window, pos], so the oldest cell it needs is
/// max(0, pos + 1 - window).  The ordering rule matches DraftSpan::rewind in muse_impl.cuh.
inline bool available(long long pos, int oldest, int window) {
    return std::max<long long>(0, pos + 1 - window) >= oldest;
}

/// Number of leading tokens of the two streams whose KV rows are unaffected by their difference: the
/// shared prefix ends at the first differing plain token, or - a picture is atomic - before the first
/// placeholder of the first picture whose framing, component count or floats differ.  Floats are read
/// in stream order; a float past the end of BOTH embeddings is simply not there to differ (a trailing
/// picture of a shorter request is still shared), but one missing on only one side is a difference.
inline size_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b, const std::vector<float>& ea,
                     const std::vector<float>& eb, int floats_per_component) {
    const size_t n = std::min(a.size(), b.size());
    const size_t fpc = (size_t) std::max(0, floats_per_component);
    size_t i = 0, f = 0;   // f: float cursor, shared by both sides (their pictures stay in lockstep)
    while (i < n) {
        if (a[i] != b[i]) return i;
        if (a[i] != image_start) {
            ++i;
            continue;
        }
        // The picture at i: count its placeholders and find its end marker on each side.
        int comps[2] = {0, 0};
        bool ended[2] = {false, false};
        const std::vector<int32_t>* ids[2] = {&a, &b};
        for (int s = 0; s < 2; ++s) {
            const std::vector<int32_t>& v = *ids[s];
            for (size_t j = i + 1; j < v.size(); ++j) {
                if (v[j] == image_end) {
                    ended[s] = true;
                    break;
                }
                if (v[j] != image_component) {   // a literal token where an embedding row belongs
                    comps[s] = -1;
                    break;
                }
                ++comps[s];
            }
        }
        if (comps[0] < 0 || comps[1] < 0 || comps[0] != comps[1] || ended[0] != ended[1]) return i + 1;
        for (int c = 0; c < comps[0]; ++c) {
            for (size_t k = 0; k < fpc; ++k) {
                const size_t x = f + (size_t) c * fpc + k;
                const bool ha = x < ea.size(), hb = x < eb.size();
                if (ha != hb || (ha && !(ea[x] == eb[x]))) return i + 1;
            }
        }
        f += (size_t) comps[0] * fpc;
        if (!ended[0]) return n;   // both streams stop mid-picture after the same placeholders
        i += (size_t) comps[0] + 2;   // past the end marker
    }
    return n;
}

/// How many embedding floats the first `tokens` ids stand for: one chunk of floats_per_component per
/// picture placeholder among them.  A restore to a position inside a picture skips that many floats of
/// the caller's embedding vector before it re-feeds the rest.
inline size_t skipped(const std::vector<int32_t>& ids, size_t tokens, int floats_per_component) {
    const size_t n = std::min(tokens, ids.size());
    size_t comps = 0;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] == image_component) ++comps;
    return comps * (size_t) std::max(0, floats_per_component);
}

/// Snapshots of the KV ring taken at batch boundaries, kept so a later request that shares a shorter
/// prefix can roll the ring back to the newest still-reachable snapshot and regrow from there.  A
/// snapshot stores the ring through the caller's own transfer callback (save on capture, restore on
/// rewind); the copies a truncate drops are never restored again.
class Checkpoints {
  public:
    /// Take a snapshot of the ring at generation position `pos` (exclusive end): `oldest` is the oldest
    /// cell the ring still holds, `ring` its size (a snapshot physically cannot cover below pos - ring),
    /// `chunk` the batch length this boundary closes, `final` whether the boundary ends a prompt, and
    /// `transfer(buf, true)` copies `nbytes` of ring state into the snapshot.  A snapshot at a position
    /// that already has one replaces it.
    template <class Transfer>
    void capture(size_t pos, int oldest, int ring, int chunk, bool final, size_t nbytes, Transfer&& transfer) {
        Entry e;
        e.pos = pos;
        e.ring = ring;
        e.chunk = chunk;
        e.final = final;
        const long long floor = (long long) pos - std::max(0, ring);
        e.oldest = std::max(oldest, floor > 0 ? (int) floor : 0);
        e.bytes.resize(nbytes);
        transfer(e.bytes.data(), true);
        for (size_t i = 0; i < list_.size(); ++i) {
            if (list_[i].pos == pos) {
                list_[i] = std::move(e);
                return;
            }
        }
        list_.push_back(std::move(e));
        std::sort(list_.begin(), list_.end(), [](const Entry& x, const Entry& y) { return x.pos < y.pos; });
    }

    /// How far back generation can restart at or below `target` when the caller's live ring holds cells
    /// from `oldest` on.  If that already covers the target's window, `target` itself is returned and
    /// nothing is restored.  Otherwise the newest snapshot at or below `target` whose stored ring still
    /// covers the window of the first query at its own position is restored (writing `oldest` back) and
    /// its position is returned - the caller regrows [position, target).  With no such snapshot the
    /// conversation must be rebuilt from the start: 0.
    template <class Transfer>
    size_t rewind(size_t target, int& oldest, int window, Transfer&& transfer) {
        if (available((long long) target, oldest, window)) return target;
        for (size_t i = list_.size(); i > 0; --i) {
            Entry& e = list_[i - 1];
            if (e.pos > target) continue;
            // The restored ring feeds the first query at e.pos; it needs [e.pos + 1 - window, e.pos).
            if ((long long) e.oldest > std::max<long long>(0, (long long) e.pos + 1 - window)) continue;
            transfer(e.bytes.data(), false);
            oldest = e.oldest;
            return e.pos;
        }
        return 0;
    }

    /// Drop every snapshot at or past `pos`: generation has moved past (or reset below) those states and
    /// their copies are unreachable from then on.  truncate(0) is a full reset.
    void truncate(size_t pos) {
        list_.erase(std::remove_if(list_.begin(), list_.end(),
                                   [pos](const Entry& e) { return e.pos >= pos; }),
                    list_.end());
    }

  private:
    struct Entry {
        size_t pos = 0;
        int oldest = 0;
        int ring = 0;
        int chunk = 0;
        bool final = false;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> list_;   // sorted by position
};

} // namespace strata::museglimmer::prefix
