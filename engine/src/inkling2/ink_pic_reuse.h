// ink_pic_reuse.h - prompt reuse for chats with pictures (0.2.25 item 2).
//
// The serve loop reuses a resident prefix (the slot's K/V and state of the last prompt, or the prompt-end checkpoint) when the new prompt starts with the
// same token ids.  Every picture is a run of the same pad id, so the ids alone cannot tell two pictures apart: a picture prefix is reused only when the
// pictures inside it are the SAME pictures, compared by a SHA-256 of the exact pixels the encoder receives (after the 8x8 checkerboard, resize and
// padding: ImageRec::pixel_values) together with the grid size, and by the position of each pad run.  A 256-bit digest is compared whole (no truncation).
// A prompt without pictures never touches any of this: its resident prefix test is the id test it always was.
//
// PicCache keeps the encoded rows of recent pictures (key = the same digest) so a later turn that sends the picture again does not run the ViT again; it has
// a hard memory cap (least recently used pictures go first, a picture larger than the cap is not kept).
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <list>
#include <map>
#include <vector>

#include "ink_manifest.h"
#include "ink_vision.h"

namespace ink2 {

using PicDigest = std::array<uint8_t, 32>;

/// One picture of an expanded prompt: the pad run [start, start + rows) and the digest of the pixels that produced it.
struct PicSpan {
    int start = 0;
    int rows = 0;
    PicDigest digest{};
};

inline bool operator==(const PicSpan& a, const PicSpan& b) noexcept {
    return a.start == b.start && a.rows == b.rows && a.digest == b.digest;
}

/// SHA-256 of what the picture encoder sees: the grid (so two different shapes of the same bytes differ), the padded size and the float pixels.
inline PicDigest picture_digest(const ImageRec& r) {
    Sha256 h;
    const int32_t dims[6] = {r.grid_h, r.grid_w, r.padded_h, r.padded_w, r.orig_h, r.orig_w};
    h.update(reinterpret_cast<const uint8_t*>(dims), sizeof dims);
    h.update(reinterpret_cast<const uint8_t*>(r.pixel_values.data()), r.pixel_values.size() * sizeof(float));
    return h.finish();
}

/// The picture spans of an expanded prompt.  `img_idx` is expand_image_pads' per-position row index (-1 = text), `recs`/`digests` are in prompt order.
inline std::vector<PicSpan> picture_spans(const std::vector<int32_t>& img_idx, const std::vector<ImageRec>& recs, const std::vector<PicDigest>& digests) {
    std::vector<PicSpan> out;
    int32_t first_row = 0;
    size_t k = 0;
    for (size_t p = 0; p < img_idx.size() && k < recs.size(); ++p) {
        if (img_idx[p] == first_row && img_idx[p] >= 0) {
            PicSpan s;
            s.start = static_cast<int>(p);
            s.rows = recs[k].num_lm_tokens();
            s.digest = digests[k];
            out.push_back(s);
            first_row += s.rows;
            ++k;
            p += static_cast<size_t>(s.rows > 0 ? s.rows - 1 : 0);
        }
    }
    return out;
}

/// Are the pictures inside the first `n` positions of a resident prefix the same as the request's?  (The token ids of the first n positions are
/// already known to be equal.)  Every picture that starts before `n` counts, even one the prefix ends inside of.
inline bool pics_match(const std::vector<PicSpan>& resident, int n, const std::vector<PicSpan>& request) {
    size_t nr = 0, nq = 0;
    while (nr < resident.size() && resident[nr].start < n) ++nr;
    while (nq < request.size() && request[nq].start < n) ++nq;
    if (nr != nq) return false;
    for (size_t i = 0; i < nr; ++i) if (!(resident[i] == request[i])) return false;
    return true;
}

/// True when position `pos` is inside a picture's pad run but not at its first row (a checkpoint there would cut a picture in two).
inline bool inside_picture(const std::vector<PicSpan>& spans, int pos) {
    for (const PicSpan& s : spans) if (pos > s.start && pos < s.start + s.rows) return true;
    return false;
}

/// Encoded rows of recent pictures, least recently used first out, with a byte cap.
class PicCache {
public:
    explicit PicCache(size_t cap_bytes = 0) : cap_(cap_bytes) {}
    void set_cap(size_t cap_bytes) { cap_ = cap_bytes; trim(); }
    size_t cap() const noexcept { return cap_; }
    size_t bytes() const noexcept { return bytes_; }
    size_t size() const noexcept { return lru_.size(); }
    /// The rows of a picture, or nullptr; a hit makes it the most recently used.
    const std::vector<float>* find(const PicDigest& d) {
        auto it = map_.find(d);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second);
        return &it->second->rows;
    }
    void put(const PicDigest& d, const std::vector<float>& rows) {
        const size_t b = rows.size() * sizeof(float);
        if (cap_ == 0 || b > cap_) return;
        auto it = map_.find(d);
        if (it != map_.end()) {
            bytes_ -= it->second->rows.size() * sizeof(float);
            lru_.erase(it->second);
            map_.erase(it);
        }
        lru_.push_front(Entry{d, rows});
        map_[d] = lru_.begin();
        bytes_ += b;
        trim();
    }
private:
    struct Entry { PicDigest digest; std::vector<float> rows; };
    void trim() {
        while (bytes_ > cap_ && !lru_.empty()) {
            auto& last = lru_.back();
            bytes_ -= last.rows.size() * sizeof(float);
            map_.erase(last.digest);
            lru_.pop_back();
        }
    }
    size_t cap_ = 0, bytes_ = 0;
    std::list<Entry> lru_;
    std::map<PicDigest, std::list<Entry>::iterator> map_;
};

}  // namespace ink2
