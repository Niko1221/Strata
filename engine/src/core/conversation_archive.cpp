#include "strata/core/conversation_archive.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <utility>

namespace strata::core {
namespace {

namespace fs = std::filesystem;

struct Blob {
    std::vector<std::vector<std::string>> blocks;   // segment names
};

std::string hex16(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) v);
    return std::string(b);
}

std::string seg_name(const uint8_t* p, size_t n) {
    return hex16(session_hash64(p, n, 0)) + ".seg";
}

// One block: link it from the base when the bytes are already there, else write it.
bool emit_block(const fs::path& dir, const fs::path& base, bool have_base, const uint8_t* p, size_t n,
                ArchiveWriteStats& stats, std::string& error) {
    const std::string name = seg_name(p, n);
    const fs::path dst = dir / name;
    std::error_code ec;
    if (fs::exists(dst, ec)) return true;   // (two identical blocks in one image)
    if (have_base && fs::exists(base / name, ec)) {
        fs::create_hard_link(base / name, dst, ec);
        if (ec) {
            ec.clear();
            fs::copy_file(base / name, dst, fs::copy_options::overwrite_existing, ec);
            if (ec) { error = "archive: cannot link " + name + ": " + ec.message(); return false; }
        }
        stats.linked += n;
    } else {
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        if (!f) { error = "archive: cannot write " + dst.string(); return false; }
        f.write((const char*) p, (std::streamsize) n);
        if (!f) { error = "archive: write error " + dst.string(); return false; }
        stats.written += n;
    }
    ++stats.segments;
    return true;
}

// The blocks of one byte range, as segment names.
bool blobs_of_bytes(const uint8_t* data, size_t total, const fs::path& dir, const fs::path& base, bool have_base,
                    Blob& out, ArchiveWriteStats& stats, std::string& error) {
    out = Blob{};
    for (size_t at = 0; at < total; at += session_archive_block_bytes) {
        const size_t n = std::min(session_archive_block_bytes, total - at);
        out.blocks.push_back({seg_name(data + at, n)});
        if (!emit_block(dir, base, have_base, data + at, n, stats, error)) return false;
    }
    return true;
}

// The blocks of one conversation buffer: visited in block-sized windows so nothing is copied whole.
bool blobs_of(const ConversationBuffer& buf, const fs::path& dir, const fs::path& base, bool have_base,
              Blob& out, ArchiveWriteStats& stats, std::string& error) {
    out = Blob{};
    const size_t total = buf.size();
    std::vector<uint8_t> window(session_archive_block_bytes);
    for (size_t at = 0; at < total; at += session_archive_block_bytes) {
        const size_t n = std::min(session_archive_block_bytes, total - at);
        if (!buf.visit(at, n, [&](const uint8_t* q, size_t cn, size_t off) {
                std::memcpy(window.data() + (off - at), q, cn);
                return true;
            })) {
            error = "archive: cannot read the image's bytes at " + std::to_string(at);
            return false;
        }
        out.blocks.push_back({seg_name(window.data(), n)});
        if (!emit_block(dir, base, have_base, window.data(), n, stats, error)) return false;
    }
    return true;
}

// A plain byte array (the checkpoints' and the live state's arrays are std::vector<uint8_t>).
bool blobs_of_vec(const std::vector<uint8_t>& v, const fs::path& dir, const fs::path& base, bool have_base,
                  Blob& out, ArchiveWriteStats& stats, std::string& error) {
    return blobs_of_bytes(v.data(), v.size(), dir, base, have_base, out, stats, error);
}

void put_blob(std::ostringstream& m, const char* key, const Blob& b) {
    m << key;
    for (const auto& one : b.blocks) m << ' ' << one[0];
    m << '\n';
}

bool read_manifest(const fs::path& path, std::map<std::string, std::string>& kv, std::vector<std::string>& lines,
                   std::string& error) {
    std::ifstream f(path / "manifest.txt");
    if (!f) { error = "archive: no manifest.txt in " + path.string(); return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) kv[line.substr(0, sp)] = line.substr(sp + 1);
        else kv[line] = "";
    }
    if (kv.count("STRARCH") == 0) { error = "archive: not an archive manifest: " + path.string(); return false; }
    return true;
}

bool read_segment_list_vec(const fs::path& dir, const std::string& list, std::vector<uint8_t>& out, size_t& bytes,
                           std::string& error) {
    std::istringstream is(list);
    std::string name;
    out.clear();
    while (is >> name) {
        const fs::path p = dir / name;
        std::ifstream f(p, std::ios::binary);
        if (!f) { error = "archive: missing segment " + name; return false; }
        f.seekg(0, std::ios::end);
        const std::streamoff n = f.tellg();
        if (n < 0) { error = "archive: cannot size " + name; return false; }
        f.seekg(0, std::ios::beg);
        const size_t at = out.size();
        out.resize(at + (size_t) n);
        if (n && !f.read((char*) out.data() + at, n)) { error = "archive: read error " + name; return false; }
        bytes += (size_t) n;
    }
    return true;
}

bool read_segment_list(const fs::path& dir, const std::string& list, ConversationBuffer& out, size_t& bytes,
                       std::string& error) {
    std::istringstream is(list);
    std::string name;
    std::vector<std::vector<uint8_t>> parts;
    size_t total = 0;
    while (is >> name) {
        const fs::path p = dir / name;
        std::ifstream f(p, std::ios::binary);
        if (!f) { error = "archive: missing segment " + name; return false; }
        f.seekg(0, std::ios::end);
        const std::streamoff n = f.tellg();
        if (n < 0) { error = "archive: cannot size " + name; return false; }
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> v((size_t) n);
        if (n && !f.read((char*) v.data(), n)) { error = "archive: read error " + name; return false; }
        total += (size_t) n;
        parts.push_back(std::move(v));
    }
    out.resize(total);
    size_t at = 0;
    for (const auto& v : parts) {
        if (!v.empty() && !out.visit(at, v.size(), [&](uint8_t* q, size_t cn, size_t off) {
                std::memcpy(q, v.data() + (off - at), cn);
                return true;
            })) {
            error = "archive: cannot assemble a segment list";
            return false;
        }
        at += v.size();
    }
    bytes += total;
    return true;
}

}  // namespace

bool session_archive_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SESSION_ARCHIVE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool session_archive_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                           const std::string& base_dir, ArchiveWriteStats& stats, std::string& error) {
    stats = ArchiveWriteStats{};
    namespace fs = std::filesystem;
    const fs::path dir(path);
    const fs::path base(base_dir);
    std::error_code ec;
    const bool have_base = !base_dir.empty() && fs::exists(base / "manifest.txt", ec);
    fs::create_directories(dir, ec);
    if (ec) { error = "archive: cannot create " + path + ": " + ec.message(); return false; }

    std::ostringstream m;
    m << "STRARCH 1\n";
    m << "model " << id.model << "\nconfig " << id.config << "\n";
    m << "tokens " << image.live.ids.size() << "\n";
    m << "cvec " << (image.cvec ? 1 : 0) << "\n";
    m << "layer_lo " << image.layer_lo << "\nlayer_hi " << image.layer_hi << "\n";
    m << "geometry";
    for (int64_t g : image.geometry) m << ' ' << g;
    m << "\n";
    m << "live.used " << image.live.used << "\n";

    // the ids of the live state
    {
        std::vector<uint8_t> ids(image.live.ids.size() * sizeof(int32_t));
        if (!ids.empty()) std::memcpy(ids.data(), image.live.ids.data(), ids.size());
        ConversationBuffer b;
        b.resize(ids.size());
        if (!ids.empty() && !b.visit(0, ids.size(), [&](uint8_t* q, size_t cn, size_t at) {
                std::memcpy(q, ids.data() + at, cn);
                return true;
            })) {
            error = "archive: cannot copy the ids";
            return false;
        }
        Blob blob;
        if (!blobs_of(b, dir, base, have_base, blob, stats, error)) return false;
        put_blob(m, "live.ids", blob);
    }
    const std::vector<uint8_t>* state[5] = {&image.live.gdn, &image.live.ple, &image.live.tails, &image.live.dead,
                                            &image.live.block_pos};
    const char* state_key[5] = {"live.gdn", "live.ple", "live.tails", "live.dead", "live.block_pos"};
    for (int p = 0; p < 5; ++p) {
        Blob blob;
        if (!blobs_of_vec(*state[p], dir, base, have_base, blob, stats, error)) return false;
        put_blob(m, state_key[p], blob);
    }
    for (size_t li = 0; li < image.kv.size(); ++li) {
        const ConversationKv& kv = image.kv[li];
        m << "kv " << li << ' ' << kv.format << ' ' << kv.cells << ' ' << kv.heads << ' ' << kv.head_dim << ' '
          << kv.page_size << ' ' << kv.pooled_rows << ' ' << kv.idx_dim << "\n";
        ConversationKv& mutable_kv = const_cast<ConversationKv&>(kv);
        ConversationBuffer* parts[5] = {&mutable_kv.k, &mutable_kv.v, &mutable_kv.k_scale, &mutable_kv.v_scale,
                                        &mutable_kv.pooled};
        for (int p = 0; p < 5; ++p) {
            Blob blob;
            if (!blobs_of(*parts[p], dir, base, have_base, blob, stats, error)) return false;
            m << "kvpart " << li << ' ' << p;
            for (const auto& one : blob.blocks) m << ' ' << one[0];
            m << "\n";
        }
    }
    // the checkpoints: ids plus their five state arrays, each the same segment scheme
    for (size_t ci = 0; ci < image.checkpoints.size(); ++ci) {
        const ConversationCheckpoint& c = image.checkpoints[ci];
        m << "ck " << ci << ' ' << c.used << ' ' << (c.pinned ? 1 : 0) << ' ' << c.dev_tag << "\n";
        std::vector<uint8_t> ids(c.ids.size() * sizeof(int32_t));
        if (!ids.empty()) std::memcpy(ids.data(), c.ids.data(), ids.size());
        ConversationBuffer b;
        b.resize(ids.size());
        if (!ids.empty() && !b.visit(0, ids.size(), [&](uint8_t* q, size_t cn, size_t at) {
                std::memcpy(q, ids.data() + at, cn);
                return true;
            })) {
            error = "archive: cannot copy a checkpoint's ids";
            return false;
        }
        Blob blob;
        if (!blobs_of(b, dir, base, have_base, blob, stats, error)) return false;
        put_blob(m, (std::string("ck.") + std::to_string(ci) + ".ids").c_str(), blob);
        const std::vector<uint8_t>* cs[5] = {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos};
        const char* ck_key[5] = {".gdn", ".ple", ".tails", ".dead", ".block_pos"};
        for (int p = 0; p < 5; ++p) {
            if (!blobs_of_vec(*cs[p], dir, base, have_base, blob, stats, error)) return false;
            put_blob(m, (std::string("ck.") + std::to_string(ci) + ck_key[p]).c_str(), blob);
        }
    }
    m << "end\n";
    const std::string text = m.str();
    const fs::path tmp = dir / "manifest.txt.tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { error = "archive: cannot write the manifest"; return false; }
        f.write(text.data(), (std::streamsize) text.size());
        if (!f) { error = "archive: manifest write error"; return false; }
    }
    fs::rename(tmp, dir / "manifest.txt", ec);
    if (ec) { error = "archive: cannot publish the manifest: " + ec.message(); return false; }
    stats.written += text.size();
    return true;
}

bool session_archive_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& out, size_t& bytes,
                          std::string& error, const SessionReadLimits& limits) {
    bytes = 0;
    if (!session_archive_enabled()) {
        error = "archive: reading an archive directory needs STRATA_SESSION_ARCHIVE=1";
        return false;
    }
    const fs::path dir(path);
    std::map<std::string, std::string> kv;
    std::vector<std::string> lines;
    if (!read_manifest(dir, kv, lines, error)) return false;
    if (kv["STRARCH"] != "1") { error = "archive: unsupported version"; return false; }
    auto num = [&](const char* k) -> long long {
        const auto it = kv.find(k);
        return it == kv.end() ? 0 : std::strtoll(it->second.c_str(), nullptr, 10);
    };
    if ((uint64_t) num("model") != id.model || (uint64_t) num("config") != id.config) {
        error = "archive: written by another model or configuration";
        return false;
    }
    if (limits.geometry) {
        std::istringstream g(kv["geometry"]);
        for (size_t i = 0; i < out.geometry.size(); ++i) g >> out.geometry[i];
        if (g.fail() || out.geometry != *limits.geometry) {
            error = "archive: saved with another model geometry than this runtime's";
            return false;
        }
    }
    out.cvec = kv["cvec"] == "1";
    out.layer_lo = (int64_t) num("layer_lo");
    out.layer_hi = (int64_t) num("layer_hi");
    out.live.used = (uint64_t) num("live.used");
    // the live state
    {
        ConversationBuffer b;
        if (!read_segment_list(dir, kv["live.ids"], b, bytes, error)) return false;
        const size_t n = b.size() / sizeof(int32_t);
        out.live.ids.resize(n);
        if (n && !b.visit(0, b.size(), [&](const uint8_t* q, size_t cn, size_t at) {
                std::memcpy(((uint8_t*) out.live.ids.data()) + at, q, cn);
                return true;
            })) {
            error = "archive: cannot read the ids";
            return false;
        }
    }
    std::vector<uint8_t>* state[5] = {&out.live.gdn, &out.live.ple, &out.live.tails, &out.live.dead, &out.live.block_pos};
    const char* state_key[5] = {"live.gdn", "live.ple", "live.tails", "live.dead", "live.block_pos"};
    for (int p = 0; p < 5; ++p)
        if (!read_segment_list_vec(dir, kv[state_key[p]], *state[p], bytes, error)) return false;
    // the layers
    {
        size_t layers = 0;
        for (const auto& line : lines)
            if (line.rfind("kv ", 0) == 0) ++layers;
        out.kv.resize(layers);
        for (const auto& line : lines) {
            if (line.rfind("kv ", 0) == 0) {
                std::istringstream is(line.substr(3));
                size_t li = 0;
                int64_t fmt = 0, cells = 0, heads = 0, hd = 0, page = 0, pooled = 0, idx = 0;
                is >> li >> fmt >> cells >> heads >> hd >> page >> pooled >> idx;
                if (is.fail() || li >= out.kv.size()) { error = "archive: bad kv line"; return false; }
                ConversationKv& layer = out.kv[li];
                layer.format = (int) fmt;
                layer.cells = cells;
                layer.heads = heads;
                layer.head_dim = hd;
                layer.page_size = page;
                layer.pooled_rows = pooled;
                layer.idx_dim = idx;
            } else if (line.rfind("kvpart ", 0) == 0) {
                std::istringstream is(line.substr(7));
                size_t li = 0, p = 0;
                if (!(is >> li >> p)) { error = "archive: bad kvpart line"; return false; }
                std::string rest;
                std::getline(is, rest);   // (an empty list - a part with no bytes - ends the line here)
                if (li >= out.kv.size() || p > 4) { error = "archive: bad kvpart line"; return false; }
                ConversationKv& layer = out.kv[li];
                ConversationBuffer* parts[5] = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale, &layer.pooled};
                if (!read_segment_list(dir, rest, *parts[p], bytes, error)) return false;
            }
        }
    }
    // the checkpoints
    for (const auto& line : lines) {
        if (line.rfind("ck ", 0) != 0) continue;
        std::istringstream is(line.substr(3));
        size_t ci = 0;
        uint64_t used = 0, dev_tag = 0;
        int pinned = 0;
        is >> ci >> used >> pinned >> dev_tag;
        if (is.fail()) { error = "archive: bad ck line"; return false; }
        if (out.checkpoints.size() <= ci) out.checkpoints.resize(ci + 1);
        ConversationCheckpoint& c = out.checkpoints[ci];
        c.used = used;
        c.pinned = pinned != 0;
        c.dev_tag = dev_tag;
        std::vector<uint8_t> raw;
        if (!read_segment_list_vec(dir, kv["ck." + std::to_string(ci) + ".ids"], raw, bytes, error)) return false;
        c.ids.resize(raw.size() / sizeof(int32_t));
        if (!raw.empty()) std::memcpy(c.ids.data(), raw.data(), raw.size());
        std::vector<uint8_t>* cs[5] = {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos};
        const char* ck_key[5] = {".gdn", ".ple", ".tails", ".dead", ".block_pos"};
        for (int p = 0; p < 5; ++p)
            if (!read_segment_list_vec(dir, kv["ck." + std::to_string(ci) + ck_key[p]], *cs[p], bytes, error)) return false;
    }
    return true;
}

}   // namespace strata::core