// The kept-conversation (slot) bookkeeping that needs no GPU: a slot's .meta file (identity, size, tokens, checkpoint
// positions) and the choice of which kept conversation a prompt continues, and from where.  The engine's serve loop
// (ds4_main.cpp) uses these; tests/dsv41/slot_test.cpp checks them alone.
//
// Slot .meta layout (little endian):
//   "DS4META2" (text-only, backwards compatible):
//     u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[],
//     u64 checkpoint count (0..19), i64 checkpoints[], u64 magic
//   "DS4META3" (with pictures, #12306):
//     same through checkpoints[], then u64 pic count, {i64 start, u64 hash, u64 len}[], u64 magic
// The magic at both ends and the .bin size make a half-written or foreign file refused, never read.
#pragma once

#include "ds4_marks.hpp"   // kMarksMax

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::ds4::slotmeta {

constexpr uint64_t kMagic = 0x324154454d345344ull;     // "DS4META2"
constexpr uint64_t kMagicV3 = 0x334154454d345344ull;   // "DS4META3"
constexpr uint64_t kMaxPics = 4096;

struct Pic {
    int64_t start = 0;
    uint64_t hash = 0;
    uint64_t len = 0;
};

// Written under a temporary name and renamed over `path` (an interrupted write leaves no half file).
inline bool write(const std::string& path, const std::string& identity, const std::vector<int32_t>& toks,
                  uint64_t bytes, const std::vector<int64_t>& cks, const std::vector<Pic>& pics = {}) {
    const std::string tmp = path + ".tmp";
    const uint64_t magic = pics.empty() ? kMagic : kMagicV3;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint64_t il = identity.size(), nt = toks.size(), nc = cks.size();
        f.write((const char*) &magic, 8);
        f.write((const char*) &il, 8);
        f.write(identity.data(), (std::streamsize) il);
        f.write((const char*) &bytes, 8);
        f.write((const char*) &nt, 8);
        f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
        f.write((const char*) &nc, 8);
        f.write((const char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)));
        if (!pics.empty()) {
            const uint64_t np = pics.size();
            f.write((const char*) &np, 8);
            for (const Pic& p : pics) {
                f.write((const char*) &p.start, 8);
                f.write((const char*) &p.hash, 8);
                f.write((const char*) &p.len, 8);
            }
        }
        f.write((const char*) &magic, 8);
        f.flush();
        if (!f) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

// false: foreign (another identity), damaged, cut short, or not plausible (no tokens, more than max_ctx, a checkpoint
// outside the tokens, or a picture span outside the tokens).
inline bool read(const std::string& path, const std::string& identity, int64_t max_ctx, std::vector<int32_t>& toks,
                 uint64_t& bytes, std::vector<int64_t>& cks, std::vector<Pic>* pics = nullptr) {
    if (pics != nullptr) pics->clear();
    std::ifstream f(path, std::ios::binary);
    uint64_t m0 = 0, il = 0, nt = 0, nc = 0, m1 = 0;
    if (!f.read((char*) &m0, 8) || (m0 != kMagic && m0 != kMagicV3) || !f.read((char*) &il, 8) || il != identity.size())
        return false;
    std::string id(il, '\0');
    if (!f.read(id.data(), (std::streamsize) il) || id != identity) return false;
    if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) max_ctx) return false;
    toks.resize(nt);
    if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) ||
        nc > 3 + (uint64_t) kMarksMax)
        return false;
    cks.resize(nc);
    if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)))) return false;
    std::vector<Pic> local_pics;
    if (m0 == kMagicV3) {
        uint64_t np = 0;
        if (!f.read((char*) &np, 8) || np > kMaxPics) return false;
        local_pics.resize((size_t) np);
        for (uint64_t i = 0; i < np; ++i) {
            Pic& p = local_pics[(size_t) i];
            if (!f.read((char*) &p.start, 8) || !f.read((char*) &p.hash, 8) || !f.read((char*) &p.len, 8)) return false;
            if (p.start < 0 || p.len == 0 || (uint64_t) p.start > nt || p.len > nt - (uint64_t) p.start) return false;
        }
    }
    if (!f.read((char*) &m1, 8) || m1 != m0) return false;
    for (int64_t c : cks)
        if (c <= 0 || (uint64_t) c > nt) return false;
    if (pics != nullptr) *pics = std::move(local_pics);
    return true;
}

// The kept conversation `prompt` continues the furthest, and where: *len is the number of the slot's tokens that are
// the prompt's (0: none).  A conversation the prompt continues whole comes back whole (len == its size); one the prompt
// leaves part way - a retried prompt, a history re-rendered without the earlier reasoning - comes back at its latest
// checkpoint the prompt still agrees with.  Only a match longer than `floor` (what the model itself can go back to)
// counts.  The last prompt token is never covered (a prompt always reads its last token).  Pictures inside the shared
// prefix must match in both position (`start`) and content (`hash`), and a checkpoint cannot cut through a picture span.
// Ties keep the earlier slot.
struct Cand {
    const std::vector<int32_t>* tokens;
    const std::vector<int64_t>* cks;
    const std::vector<Pic>* pics = nullptr;
};
inline size_t pick(const std::vector<Cand>& slots, const std::vector<int>& prompt, size_t floor, size_t* len,
                   const std::vector<Pic>& want_pics = {}) {
    *len = 0;
    if (prompt.size() < 2) return SIZE_MAX;
    auto same_pic = [](const std::vector<Pic>& v, const Pic& q) {
        for (const Pic& x : v)
            if (x.start == q.start && x.hash == q.hash) return true;
        return false;
    };
    static const std::vector<Pic> kNoPics;
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::vector<int32_t>& t = *slots[i].tokens;
        const std::vector<Pic>& spics = slots[i].pics != nullptr ? *slots[i].pics : kNoPics;
        const size_t lim = std::min(t.size(), prompt.size() - 1);
        size_t c = 0;
        while (c < lim && t[c] == prompt[c]) ++c;
        for (const Pic& q : want_pics)
            if (q.start >= 0 && (size_t) q.start < c && !same_pic(spics, q)) c = (size_t) q.start;
        for (const Pic& q : spics)
            if (q.start >= 0 && (size_t) q.start < c && !same_pic(want_pics, q)) c = (size_t) q.start;
        size_t u = c == t.size() ? c : 0;
        if (u == 0)
            for (int64_t k : *slots[i].cks) {
                if ((size_t) k > c || (size_t) k <= u) continue;
                bool straddles = false;
                for (const Pic& q : spics)
                    if (q.start < k && q.start + (int64_t) q.len > k) straddles = true;
                if (!straddles) u = (size_t) k;
            }
        if (u > *len && u > floor) {
            best = i;
            *len = u;
        }
    }
    return best;
}

}  // namespace strata::ds4::slotmeta
