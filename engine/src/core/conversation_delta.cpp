#include "strata/core/conversation_delta.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>

namespace strata::core {
namespace {

constexpr char kMagic[8] = {'S', 'T', 'R', 'D', 'E', 'L', 'T', 'A'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kHeader = 64;

struct DeltaHeader {
    uint64_t model = 0, config = 0, base_tokens = 0, new_tokens = 0, layers = 0;
};

void put_u32(std::string& s, uint32_t v) { s.append((const char*) &v, 4); }
void put_u64(std::string& s, uint64_t v) { s.append((const char*) &v, 8); }
void put_i64(std::string& s, int64_t v) { s.append((const char*) &v, 8); }
void put_blob(std::string& s, const void* p, size_t n) {
    put_u64(s, (uint64_t) n);
    s.append((const char*) p, n);
}

class Reader {
public:
    explicit Reader(std::string s) : s_(std::move(s)) {}
    bool u32(uint32_t& v) { return take(&v, 4); }
    bool u64(uint64_t& v) { return take(&v, 8); }
    bool i64(int64_t& v) { return take(&v, 8); }
    bool blob(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        if (!u64(n)) return false;
        if (n > s_.size() - off_) return false;
        v.assign((const uint8_t*) s_.data() + off_, (const uint8_t*) s_.data() + off_ + n);
        off_ += (size_t) n;
        return true;
    }
    bool done() const { return off_ + 8 == s_.size(); }   // the trailing checksum
    uint64_t checksum() const {
        uint64_t v = 0;
        std::memcpy(&v, s_.data() + off_, 8);
        return v;
    }
    std::string tail(size_t n) const { return s_.substr(off_, n); }

private:
    bool take(void* p, size_t n) {
        if (off_ + n > s_.size()) return false;
        std::memcpy(p, s_.data() + off_, n);
        off_ += n;
        return true;
    }
    const std::string s_;   // owned: the header parse runs on a substring of the body
    size_t off_ = 0;
};

bool read_file(const std::string& path, std::string& out, std::string& error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "delta: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) { error = "delta: cannot size " + path; return false; }
    out.resize((size_t) n);
    f.seekg(0, std::ios::beg);
    if (n && !f.read(out.data(), n)) { error = "delta: read error " + path; return false; }
    return true;
}

bool write_file(const std::string& path, const std::string& body, std::string& error) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { error = "delta: cannot write " + path; return false; }
    f.write(body.data(), (std::streamsize) body.size());
    if (!f) { error = "delta: write error " + path; return false; }
    return true;
}

ConversationBuffer* part_of(ConversationKv& kv, int p) {
    switch (p) {
        case 0: return &kv.k;
        case 1: return &kv.v;
        case 2: return &kv.k_scale;
        case 3: return &kv.v_scale;
        default: return &kv.pooled;
    }
}

}  // namespace

bool session_delta_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SESSION_DELTA");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool session_delta_write(const std::string& path, const std::string& base_path, const SavedConversation& image,
                         int64_t from_tokens, const SessionFileIdentity& id, size_t& bytes, std::string& error) {
    bytes = 0;
    const int64_t depth = (int64_t) image.live.ids.size();
    if (from_tokens <= 0 || from_tokens >= depth) {
        error = "delta: the base depth " + std::to_string(from_tokens) + " is not inside the image (" +
                std::to_string(depth) + " tokens)";
        return false;
    }
    // The base must be the archive this delta extends: its own depth is the from_tokens the caller names.
    SavedConversation base;
    size_t base_bytes = 0;
    std::string why;
    SessionReadLimits limits;
    if (!session_file_read(base_path, id, base, base_bytes, why, limits)) {
        error = "delta: base archive: " + why;
        return false;
    }
    if ((int64_t) base.live.ids.size() != from_tokens) {
        error = "delta: the base holds " + std::to_string(base.live.ids.size()) + " tokens, not " +
                std::to_string(from_tokens);
        return false;
    }
    if (base.kv.size() != image.kv.size()) {
        error = "delta: the image's layers do not match the base's";
        return false;
    }
    std::string body(kMagic, sizeof kMagic);
    put_u32(body, kVersion);
    put_u32(body, kHeader);
    put_u64(body, id.model);
    put_u64(body, id.config);
    put_u64(body, (uint64_t) from_tokens);
    put_u64(body, (uint64_t) depth);
    put_u64(body, (uint64_t) image.kv.size());
    body.resize(kHeader, '\0');
    // the tokens past the base
    std::vector<int32_t> ids_tail(image.live.ids.begin() + (std::ptrdiff_t) from_tokens, image.live.ids.end());
    put_blob(body, ids_tail.data(), ids_tail.size() * sizeof(int32_t));
    // per layer: its geometry, then the bytes of each part past the base's
    for (size_t li = 0; li < image.kv.size(); ++li) {
        const ConversationKv& kv = image.kv[li];
        const ConversationKv& bkv = base.kv[li];
        put_i64(body, kv.format);
        put_i64(body, kv.cells);
        put_i64(body, kv.heads);
        put_i64(body, kv.head_dim);
        put_i64(body, kv.page_size);
        put_i64(body, kv.pooled_rows);
        put_i64(body, kv.idx_dim);
        for (int p = 0; p < 5; ++p) {
            ConversationBuffer& src = *part_of(const_cast<ConversationKv&>(kv), p);
            const size_t base_len = part_of(const_cast<ConversationKv&>(bkv), p)->size();
            const size_t full_len = src.size();
            if (full_len < base_len) {
                error = "delta: the image's K/V is shorter than the base's (layer " + std::to_string(li) + ")";
                return false;
            }
            const size_t add = full_len - base_len;
            std::vector<uint8_t> tail(add);
            if (add && !src.visit(base_len, add, [&](const uint8_t* q, size_t cn, size_t at) {
                    std::memcpy(tail.data() + (at - base_len), q, cn);
                    return true;
                })) {
                error = "delta: cannot read the K/V tail (layer " + std::to_string(li) + ")";
                return false;
            }
            put_blob(body, tail.data(), tail.size());
        }
    }
    // the checksum over everything before it
    const uint64_t sum = session_hash64(body.data(), body.size(), 0);
    put_u64(body, sum);
    if (!write_file(path, body, error)) return false;
    bytes = body.size();
    return true;
}

bool session_delta_read(const std::string& base_path, const std::vector<std::string>& deltas,
                        const SessionFileIdentity& id, SavedConversation& out, size_t& bytes, std::string& error,
                        const SessionReadLimits& limits) {
    bytes = 0;
    if (!session_delta_enabled()) {
        error = "delta: reading deltas needs STRATA_SESSION_DELTA=1";
        return false;
    }
    size_t base_bytes = 0;
    if (!session_file_read(base_path, id, out, base_bytes, error, limits)) return false;
    bytes += base_bytes;
    for (const std::string& path : deltas) {
        std::string body;
        if (!read_file(path, body, error)) return false;
        if (body.size() < kHeader + 8 || std::memcmp(body.data(), kMagic, sizeof kMagic) != 0) {
            error = "delta: not a delta file: " + path;
            return false;
        }
        Reader r(body.substr(sizeof kMagic));   // the magic was checked above
        uint32_t version = 0, hsize = 0;
        DeltaHeader h;
        if (!r.u32(version) || !r.u32(hsize) || !r.u64(h.model) || !r.u64(h.config) || !r.u64(h.base_tokens) ||
            !r.u64(h.new_tokens) || !r.u64(h.layers) || hsize > body.size()) {
            error = "delta: header truncated: " + path;
            return false;
        }
        if (version != kVersion || hsize != kHeader) {
            error = "delta: unsupported version: " + path;
            return false;
        }
        if (h.model != id.model || h.config != id.config) {
            error = "delta: written by another model or configuration: " + path;
            return false;
        }
        if (h.base_tokens != (uint64_t) out.live.ids.size()) {
            error = "delta: the chain does not line up (" + path + " extends " + std::to_string(h.base_tokens) +
                    ", the image holds " + std::to_string(out.live.ids.size()) + ")";
            return false;
        }
        if (h.layers != out.kv.size()) {
            error = "delta: the layer count differs: " + path;
            return false;
        }
        // the engine's own bytes: everything after the fixed header
        Reader payload(body.substr(kHeader));
        std::vector<uint8_t> ids_tail;
        if (!payload.blob(ids_tail)) { error = "delta: ids truncated: " + path; return false; }
        out.live.ids.insert(out.live.ids.end(), (const int32_t*) ids_tail.data(),
                            (const int32_t*) (ids_tail.data() + ids_tail.size()));
        for (size_t li = 0; li < out.kv.size(); ++li) {
            ConversationKv& kv = out.kv[li];
            int64_t cells = 0, heads = 0, head_dim = 0, page = 0, pooled = 0, idx = 0, format = 0;
            if (!payload.i64(format) || !payload.i64(cells) || !payload.i64(heads) || !payload.i64(head_dim) ||
                !payload.i64(page) || !payload.i64(pooled) || !payload.i64(idx)) {
                error = "delta: layer geometry truncated: " + path;
                return false;
            }
            for (int p = 0; p < 5; ++p) {
                ConversationBuffer& b = *part_of(kv, p);
                std::vector<uint8_t> add;
                if (!payload.blob(add)) { error = "delta: K/V tail truncated: " + path; return false; }
                if (add.empty()) continue;
                const size_t have = b.size();
                ConversationBuffer grown;
                grown.resize(have + add.size());
                if (have && !b.visit(0, have, [&](const uint8_t* q, size_t cn, size_t at) {
                        return grown.visit(at, cn, [&](uint8_t* w, size_t cn2, size_t) {
                            std::memcpy(w, q, cn2);
                            return true;
                        });
                    })) {
                    error = "delta: cannot carry the base's K/V over: " + path;
                    return false;
                }
                if (!grown.visit(have, add.size(), [&](uint8_t* q, size_t cn, size_t at) {
                        std::memcpy(q, add.data() + (at - have), cn);
                        return true;
                    })) {
                    error = "delta: cannot apply the K/V tail: " + path;
                    return false;
                }
                b = std::move(grown);
            }
            kv.cells = cells;
            kv.pooled_rows = pooled;
            kv.format = (int) format;
            kv.heads = heads;
            kv.head_dim = head_dim;
            kv.page_size = page;
            kv.idx_dim = idx;
        }
        if (!payload.done()) {
            error = "delta: trailing bytes: " + path;
            return false;
        }
        const uint64_t want = session_hash64(body.data(), body.size() - 8, 0);
        uint64_t got = 0;
        std::memcpy(&got, body.data() + body.size() - 8, 8);
        if (want != got) {
            error = "delta: checksum mismatch: " + path;
            return false;
        }
        bytes += body.size();
    }
    return true;
}

}   // namespace strata::core