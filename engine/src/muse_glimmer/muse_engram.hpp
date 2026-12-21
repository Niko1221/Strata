#pragma once
#include "muse_draft.hpp"
#include <algorithm>
#include <bit>
#include <span>

namespace strata::muse_glimmer {

// Fixed predictions compiled from the frozen DSV4.1 Engram and its Julietta
// reader. Keys and values are Muse IDs. This file contains no DSV embeddings.
// All proposals are tentative until the ordinary Muse target verifies them.
class MuseEngram {
    struct Row {
        int32_t a, b, token;
        float calibrated;
        uint64_t key() const {
            return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        }
    };
    static_assert(sizeof(Row) == 16);
    std::vector<Row> table_;

    static uint32_t word(const unsigned char* p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }

public:
    size_t size() const { return table_.size(); }
    static MuseEngram parse(std::span<const unsigned char> raw, int64_t vocab) {
        if (raw.size() < 28 || std::memcmp(raw.data(), "MGENGR01", 8) ||
            vocab != draft::vocab || word(raw.data()+8) != uint32_t(vocab) ||
            word(raw.data()+16) != 2 || word(raw.data()+20) != 0)
            throw std::runtime_error("invalid Muse Engram header or vocabulary");
        const uint32_t count = word(raw.data()+12);
        if (!count || count > 16384 || raw.size() != 28 + count * sizeof(Row) ||
            draft::checksum(raw.data(), raw.size()-4) != word(raw.data()+raw.size()-4))
            throw std::runtime_error("invalid Muse Engram size or checksum");
        MuseEngram result;
        result.table_.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto* p = raw.data()+24+i*sizeof(Row);
            if (word(p) >= vocab || word(p+4) >= vocab || word(p+8) >= vocab)
                throw std::runtime_error("Muse Engram token outside vocabulary");
            Row row{int32_t(word(p)), int32_t(word(p+4)), int32_t(word(p+8)),
                    std::bit_cast<float>(word(p+12))};
            if (!(row.calibrated > 0 && row.calibrated <= 1) ||
                (i && result.table_.back().key() >= row.key()))
                throw std::runtime_error("invalid Muse Engram confidence or key order");
            result.table_.push_back(row);
        }
        return result;
    }
    static MuseEngram read(const std::string& path, int64_t vocab) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const std::streamoff bytes = file.tellg();
        if (!file || bytes < 28 || bytes > 28 + 16384 * 16)
            throw std::runtime_error("invalid Muse Engram file");
        std::vector<unsigned char> raw(static_cast<size_t>(bytes));
        if (!file.seekg(0).read(reinterpret_cast<char*>(raw.data()), bytes))
            throw std::runtime_error("short Muse Engram file");
        return parse(raw, vocab);
    }
    bool propose(std::span<const int32_t> hist, std::span<int64_t> proposal) const {
        if (hist.size() < 2 || proposal.size() < 3 || table_.empty()) return false;
        uint32_t a = uint32_t(hist[hist.size()-2]), b = uint32_t(hist.back());
        proposal[0] = b;
        size_t n = 1;
        for (; n < proposal.size(); ++n) {
            const uint64_t key = (uint64_t(a) << 32) | b;
            const auto row = std::lower_bound(table_.begin(), table_.end(), key,
                [](const Row& r, uint64_t sought) { return r.key() < sought; });
            if (row == table_.end() || row->key() != key) break;
            a = b;
            b = uint32_t(row->token);
            proposal[n] = b;
        }
        // A full verification block is expensive. Abstain unless the reader
        // supplies at least two tokens. Complete the fixed-width block with
        // a valid repeat guess. Even the first disagreement comes from Muse.
        if (n < 3) return false;
        std::fill(proposal.begin()+n, proposal.end(), int64_t(b));
        return true;
    }
};

}  // namespace strata::muse_glimmer
