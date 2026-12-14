// CPU-only S1 tests for the Route A v2 delta store.  No CUDA, no model.
#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <string>
#include <vector>
#include <thread>
#include <chrono>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace strata::core;
using namespace strata::core::delta;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL (check %d): %s\n", checks, label); std::exit(1); }
}
void check_eq(uint64_t a, uint64_t b, const char* label) {
    if (a != b) std::fprintf(stderr, "  got %llu expected %llu\n", (unsigned long long) a, (unsigned long long) b);
    check(a == b, label);
}

struct LayerSpec {
    bool indexed = true;
    int64_t heads = 1, head_dim = 4, idx_dim = 4;
    uint64_t scale_bpc = 0;  // bytes per cell for k_scale/v_scale
};
struct Model {
    std::vector<LayerSpec> layers;
};
struct StateSpec {
    size_t gdn = 64, ple = 16, tails = 32, block_pos = 8;
};

uint8_t det(uint64_t seed, int layer, int part, uint64_t page, int head, int cell, int byte) {
    uint64_t x = seed ^ (uint64_t) (layer + 1) * 0x9E3779B97F4A7C15ull;
    x ^= (uint64_t) (part + 1) * 0xC2B2AE3D27D4EB4Full;
    x ^= (page + 1) * 0x165667B19E3779F9ull;
    x ^= (uint64_t) (head + 1) * 0x85EBCA77C2B2AE63ull;
    x ^= (uint64_t) (cell + 1) * 0x27D4EB2F165667C5ull;
    x ^= (uint64_t) (byte + 1) * 0x9E3779B185EBCA87ull;
    x ^= x >> 33; x *= 0xC2B2AE3D27D4EB4Full; x ^= x >> 29;
    return (uint8_t) x;
}

void fill_buffer(ConversationBuffer& b, size_t n, const std::function<uint8_t(size_t)>& fn) {
    b.resize(n);
    if (!n) return;
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = fn(at + i);
        return true;
    });
}
void fill_vec(std::vector<uint8_t>& v, size_t n, const std::function<uint8_t(size_t)>& fn) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = fn(i);
}

uint64_t part_bpc(const LayerSpec& l, int p) {
    if (p == 0 || p == 1) return (uint64_t) l.heads * (uint64_t) l.head_dim;
    if (p == 2 || p == 3) return l.scale_bpc;
    return 0;
}

ConversationCheckpoint state_for(const Model& model, const StateSpec& spec, uint64_t tokens, uint64_t seed) {
    ConversationCheckpoint c;
    for (uint64_t i = 0; i < tokens; ++i) c.ids.push_back((int32_t) (1000 + i));
    if (tokens > 2) c.imgs.push_back({2, 0x1234});
    fill_vec(c.gdn, spec.gdn, [&](size_t i) { return det(seed, 0, 4, 0, 0, 0, (int) i); });
    fill_vec(c.ple, spec.ple, [&](size_t i) { return det(seed, 1, 4, 0, 0, 0, (int) i); });
    fill_vec(c.tails, spec.tails, [&](size_t i) { return det(seed, 2, 4, 0, 0, 0, (int) i); });
    fill_vec(c.block_pos, spec.block_pos, [&](size_t i) { return det(seed, 3, 4, 0, 0, 0, (int) i); });
    // dead: the pooled boundary row at tokens/4 for each indexed layer.
    size_t nidx = 0;
    for (const auto& l : model.layers) if (l.indexed) ++nidx;
    c.dead.resize(nidx * (size_t) model.layers[0].idx_dim * 4);
    size_t at = 0;
    for (const auto& l : model.layers) {
        if (!l.indexed) continue;
        const uint64_t rb = (uint64_t) l.idx_dim * 4;
        const uint64_t row = tokens / 4;
        for (uint64_t b = 0; b < rb; ++b) c.dead[at + (size_t) b] = det(seed, (int) (&l - model.layers.data()), 4, row, 0, 0, (int) b);
        at += rb;
    }
    c.used = 17;
    return c;
}

SavedConversation make_image(const Model& model, uint64_t tokens, uint64_t seed, const StateSpec& spec,
                             bool zero_tail, const std::vector<uint64_t>& checkpoint_tokens = {}) {
    SavedConversation img;
    for (size_t i = 0; i < img.geometry.size(); ++i) img.geometry[i] = 10 + (int64_t) i;
    img.layer_lo = 0;
    img.layer_hi = (int64_t) model.layers.size();
    img.cvec = true;
    img.live = state_for(model, spec, tokens, seed);
    for (uint64_t t : checkpoint_tokens) img.checkpoints.push_back(state_for(model, spec, t, seed));
    img.kv.resize(model.layers.size());
    const uint64_t cells = ((tokens + 3) / 4) * 4;
    for (size_t li = 0; li < model.layers.size(); ++li) {
        const auto& l = model.layers[li];
        auto& kv = img.kv[li];
        kv.format = 1;
        kv.cells = (int64_t) cells;
        kv.heads = l.heads; kv.head_dim = l.head_dim; kv.page_size = 4;
        kv.pooled_rows = l.indexed ? (int64_t) (tokens / 4 + 1) : 0;
        kv.idx_dim = l.idx_dim;
        for (int p = 0; p < 4; ++p) {
            const uint64_t bpc = part_bpc(l, p);
            const uint64_t page_bytes = bpc * 4;
            ConversationBuffer* b = p == 0 ? &kv.k : p == 1 ? &kv.v : p == 2 ? &kv.k_scale : &kv.v_scale;
            fill_buffer(*b, (size_t) (cells * bpc), [&](size_t off) {
                const uint64_t pg = off / (page_bytes ? page_bytes : 1);
                const uint64_t in_page = page_bytes ? off % page_bytes : 0;
                const uint64_t per_head_cell = l.heads ? bpc / (uint64_t) l.heads : 0;
                const int head = per_head_cell ? (int) (in_page / (per_head_cell * 4)) : 0;
                const uint64_t cell = per_head_cell ? (in_page % (per_head_cell * 4)) / per_head_cell : 0;
                const int byte = per_head_cell ? (int) (in_page % per_head_cell) : 0;
                const uint64_t abs_cell = pg * 4 + cell;
                if (zero_tail && abs_cell >= tokens) return (uint8_t) 0;
                return det(seed, (int) li, p, pg, head, (int) cell, byte);
            });
        }
        if (l.indexed) {
            const uint64_t rb = (uint64_t) l.idx_dim * 4;
            const uint64_t rows = tokens / 4 + 1;
            fill_buffer(kv.pooled, (size_t) (rows * rb), [&](size_t off) {
                const uint64_t row = off / (rb ? rb : 1);
                const int byte = rb ? (int) (off % rb) : 0;
                return det(seed, (int) li, 4, row, 0, 0, byte);
            });
        }
    }
    return img;
}

bool same_kv(const ConversationKv& a, const ConversationKv& b, bool compare_all) {
    if (a.format != b.format || a.cells != b.cells || a.heads != b.heads || a.head_dim != b.head_dim ||
        a.page_size != b.page_size || a.pooled_rows != b.pooled_rows || a.idx_dim != b.idx_dim) return false;
    if (!(a.k == b.k) || !(a.v == b.v) || !(a.k_scale == b.k_scale) || !(a.v_scale == b.v_scale)) return false;
    if (compare_all) return a.pooled == b.pooled;
    return true;
}

void compare_image(const SavedConversation& got, const SavedConversation& want, const char* label) {
    check(got.geometry == want.geometry, (std::string(label) + ": geometry").c_str());
    check(got.layer_lo == want.layer_lo && got.layer_hi == want.layer_hi, (std::string(label) + ": carve").c_str());
    check(got.cvec == want.cvec, (std::string(label) + ": cvec").c_str());
    check(got.live.ids == want.live.ids, (std::string(label) + ": ids").c_str());
    check(got.live.imgs == want.live.imgs, (std::string(label) + ": images").c_str());
    check(got.kv.size() == want.kv.size(), (std::string(label) + ": layer count").c_str());
    for (size_t i = 0; i < std::min(got.kv.size(), want.kv.size()); ++i)
        check(same_kv(got.kv[i], want.kv[i], true), (std::string(label) + ": kv " + std::to_string(i)).c_str());
    check(got.live.gdn == want.live.gdn, (std::string(label) + ": gdn").c_str());
    check(got.live.ple == want.live.ple, (std::string(label) + ": ple").c_str());
    check(got.live.tails == want.live.tails, (std::string(label) + ": tails").c_str());
    check(got.live.dead == want.live.dead, (std::string(label) + ": dead").c_str());
    check(got.live.block_pos == want.live.block_pos, (std::string(label) + ": block_pos").c_str());
}

std::string mkdtemp_dir() {
    char tmpl[] = "/tmp/strata-delta-s1-XXXXXX";
    char* p = ::mkdtemp(tmpl);
    check(p != nullptr, "mkdtemp");
    return p;
}
uint64_t file_hash(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return session_hash64(b.data(), b.size(), 0);
}
struct Snap {
    std::map<std::string, std::tuple<ino_t, uint64_t, int64_t, uint64_t>> files;  // ino,size,mtime,hash
};
uint64_t snapshot_bytes(const std::string& dir) {
    uint64_t n = 0;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file()) {
            struct stat st{};
            if (::lstat(e.path().c_str(), &st) == 0) n += (uint64_t) st.st_size;
        }
    return n;
}
Snap snapshot(const std::string& dir, bool payload_only) {
    Snap s;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        std::string n = e.path().filename().string();
        if (n == "head" || n == ".lock") continue;
        if (payload_only && !(n.rfind("s-", 0) == 0 || n.rfind("st-", 0) == 0 || n.rfind("base-v1.", 0) == 0 ||
                              n.rfind("manifest.", 0) == 0))
            continue;
        struct stat st{};
        check(::lstat(e.path().c_str(), &st) == 0, "lstat snapshot");
        s.files[n] = {st.st_ino, (uint64_t) st.st_size, (int64_t) st.st_mtim.tv_sec, file_hash(e.path())};
    }
    return s;
}
void check_snapshot_unchanged(const Snap& before, const std::string& dir, const char* label) {
    for (const auto& [name, old] : before.files) {
        const fs::path p = fs::path(dir) / name;
        check(fs::exists(p), (std::string(label) + ": file vanished " + name).c_str());
        struct stat st{};
        check(::lstat(p.c_str(), &st) == 0, "lstat after");
        check(std::get<0>(old) == st.st_ino, (std::string(label) + ": inode changed " + name).c_str());
        check(std::get<1>(old) == (uint64_t) st.st_size, (std::string(label) + ": size changed " + name).c_str());
        check(std::get<2>(old) == (int64_t) st.st_mtim.tv_sec, (std::string(label) + ": mtime changed " + name).c_str());
        check(std::get<3>(old) == file_hash(p), (std::string(label) + ": hash changed " + name).c_str());
    }
}

Model tiny_model() {
    Model m;
    m.layers = {{true, 1, 4, 4, 0}, {true, 1, 4, 4, 0}, {false, 1, 4, 4, 0}};
    return m;
}
Model prod_model() {
    Model m;
    for (int i = 0; i < 10; ++i) m.layers.push_back({true, 2, 256, 128, 16});
    m.layers.push_back({false, 2, 256, 128, 16});
    return m;
}
StoreIdentity identity_for(const SavedConversation& img, uint64_t config = 0xABCDEF) {
    SessionFileIdentity files;
    files.model = 0x12345678;
    files.config = config;
    StoreIdentity id = store_identity_for(img, files);
#ifdef STRATA_WITH_LOOP
    id.loop_key = img.loop_key;
#endif
    return id;
}
bool make_store(const std::string& path, const SavedConversation& img, uint64_t seed, AppendResult* result = nullptr,
                uint64_t max_segment_pages = 0) {
    std::vector<SessionKvSource> sources;
    std::string error;
    const bool ok_sources = store_image_sources(img, sources, error);
    check(ok_sources, error.c_str());
    StoreIdentity id = identity_for(img);
    AppendInput in;
    in.meta = &img;
    in.kv = &sources;
    in.live_tokens = img.live.ids.size();
    in.include_state = true;
    AppendOptions opt;
    if (max_segment_pages) opt.max_segment_pages = max_segment_pages;
    AppendResult local;
    const bool ok_append = store_append(path, id, in, opt, local, error);
    check(ok_append, error.c_str());
    if (result) *result = local;
    (void) seed;
    return true;
}
bool append_store(const std::string& path, const SavedConversation& img, uint64_t unchanged, uint64_t base_id,
                  uint64_t kv_chain, bool exact_check, AppendResult* result = nullptr) {
    std::vector<SessionKvSource> sources;
    std::string error;
    const bool ok_sources = store_image_sources(img, sources, error);
    check(ok_sources, error.c_str());
    StoreIdentity id = identity_for(img);
    AppendInput in;
    in.meta = &img;
    in.kv = &sources;
    in.live_tokens = img.live.ids.size();
    in.unchanged_tokens = unchanged;
    in.base_image_id = base_id;
    in.kv_chain_id = kv_chain;
    in.exact_prefix_check = exact_check;
    in.include_state = true;
    AppendOptions opt;
    AppendResult local;
    const bool ok = store_append(path, id, in, opt, local, error);
    if (!ok) {
        std::fprintf(stderr, "  append failed: %s\n", error.c_str());
        check(false, "append_store");
    }
    if (result) *result = local;
    return true;
}
StoreProvenance provenance_from(const OpenResult& o) {
    StoreProvenance p;
    p.store_id = o.store_id;
    p.base_image_id = o.head_commit_id;
    p.head_tokens = o.committed_tokens;
    p.head_kv_chain_id = o.kv_chain_id;
    p.first_dirty = o.committed_tokens;
    for (const auto& c : o.checkpoints)
        if (c.has_state && c.tokens <= p.head_tokens)
            p.chain.push_back({c.tokens, c.kv_chain_id, c.token_chain_hash});
    std::sort(p.chain.begin(), p.chain.end(), [](const ChainPoint& a, const ChainPoint& b) { return a.tokens < b.tokens; });
    return p;
}
bool append_branch_store(const std::string& path, const SavedConversation& img, uint64_t fork_at, bool rewind,
                         StoreId exact_state, bool exact_check, AppendResult* result, std::string& error,
                         StatePolicy policy = StatePolicy::exact) {
    std::vector<SessionKvSource> sources;
    if (!store_image_sources(img, sources, error)) return false;
    StoreIdentity id = identity_for(img);
    AppendInput in;
    in.meta = &img;
    in.kv = &sources;
    in.live_tokens = img.live.ids.size();
    in.allow_branch = true;
    in.fork_at = fork_at;
    in.rewind = rewind;
    in.exact_state_at_fork = exact_state;
    in.exact_prefix_check = exact_check;
    in.include_state = policy != StatePolicy::kv_only;
    in.state_policy = policy;
    AppendOptions opt;
    AppendResult local;
    const bool ok = store_append(path, id, in, opt, local, error);
    if (result) *result = local;
    return ok;
}
void mutate_after(SavedConversation& img, uint64_t from, int32_t add) {
    for (size_t i = (size_t) from; i < img.live.ids.size(); ++i) img.live.ids[i] += add;
}
void restore_check(const std::string& path, const SavedConversation& expected, const char* label) {
    StoreIdentity id = identity_for(expected);
    SavedConversation got;
    RestorePlan plan;
    IoStats io;
    std::string error;
    const bool ok_restore = store_restore(path, id, expected.live.ids.size(), true, {}, got, &plan, &io, error);
    check(ok_restore, error.c_str());
    compare_image(got, expected, label);
}


bool try_append(const std::string& path, const SavedConversation& img, uint64_t unchanged, uint64_t base_id,
                uint64_t kv_chain, bool exact_check, std::string& error, StoreStatus* status = nullptr) {
    std::vector<SessionKvSource> sources;
    if (!store_image_sources(img, sources, error)) return false;
    StoreIdentity id = identity_for(img);
    AppendInput in;
    in.meta = &img;
    in.kv = &sources;
    in.live_tokens = img.live.ids.size();
    in.unchanged_tokens = unchanged;
    in.base_image_id = base_id;
    in.kv_chain_id = kv_chain;
    in.exact_prefix_check = exact_check;
    in.include_state = true;
    AppendOptions opt;
    AppendResult out;
    return store_append(path, id, in, opt, out, error, status);
}
bool try_restore(const std::string& path, const SavedConversation& want, uint64_t target, SavedConversation& got,
                 std::string& error, RestorePlan* plan = nullptr) {
    StoreIdentity id = identity_for(want);
    IoStats io;
    return store_restore(path, id, target, true, {}, got, plan, &io, error);
}
bool slurp(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}
const CheckpointInfo* ckpt_at(const OpenResult& o, uint64_t t) {
    for (const auto& c : o.checkpoints) if (c.tokens == t) return &c;
    return nullptr;
}
void set_pooled_row(SavedConversation& img, uint64_t row, uint8_t value, bool set_dead) {
    size_t idx = 0;
    for (auto& kv : img.kv) {
        if (kv.pooled_rows <= 0) continue;
        const size_t rb = (size_t) kv.idx_dim * 4;
        const size_t off = (size_t) row * rb;
        check(kv.pooled.visit(off, rb, [&](uint8_t* p, size_t n, size_t) { std::memset(p, value, n); return true; }),
              "set pooled row");
        if (set_dead) {
            check(img.live.dead.size() >= (idx + 1) * rb, "set dead row size");
            std::memset(img.live.dead.data() + idx * rb, value, rb);
        }
        ++idx;
    }
}

std::vector<fs::path> files_by_prefix(const std::string& dir, const std::string& prefix) {
    std::vector<fs::path> out;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().filename().string().rfind(prefix, 0) == 0) out.push_back(e.path());
    std::sort(out.begin(), out.end());
    return out;
}
uint32_t read_u32_at(const fs::path& p, size_t off) {
    std::ifstream f(p, std::ios::binary);
    uint32_t v = 0;
    f.seekg((std::streamoff) off);
    f.read(reinterpret_cast<char*>(&v), sizeof v);
    return v;
}
void expect_pooled_row(const SavedConversation& img, uint64_t target, size_t layer, size_t row) {
    const auto& l = img.kv[layer];
    check(l.idx_dim > 0, "pooled layer");
    std::vector<uint8_t> rowbytes((size_t) l.idx_dim * 4);
    check(l.pooled.read(rowbytes.data(), (size_t) (row * l.idx_dim * 4), rowbytes.size()), "pooled row read");
    size_t idx = 0;
    for (size_t i = 0; i < layer; ++i) if (img.kv[i].pooled_rows > 0) ++idx;
    check(img.live.dead.size() >= (idx + 1) * rowbytes.size(), "dead row size");
    check(std::memcmp(rowbytes.data(), img.live.dead.data() + idx * rowbytes.size(), rowbytes.size()) == 0,
          "pooled boundary row equals dead");
    (void) target;
}

}  // namespace

int main() {
    // B1a-1: manifest v2, stable per-store id, 192 B v2 branch log, v2 entry round-trip.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 201, {}, false);
        AppendResult base_result;
        make_store(path, base, 201, &base_result);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        check(!open.store_id.zero(), "B1a manifest v2: store_id is set");
        check_eq(open.branches.size(), 1, "B1a manifest v2: one branch");
        check(open.branches[0].default_branch, "B1a manifest v2: default branch flagged");
        check_eq(open.branches[0].log_entry_bytes, 192, "B1a branch log: 192 B v2 entries");
        check(open.branch == open.branches[0].id, "B1a manifest v2: open branch is the list branch");
        check_eq(base_result.branch_count, 1, "B1a base result: branch count");

        const auto manifests = files_by_prefix(store_directory(path), "manifest.");
        check_eq(manifests.size(), 1, "B1a manifest v2: one manifest generation");
        check(read_u32_at(manifests[0], 8) == 2, "B1a manifest v2: version 2 on disk");
        const auto logs = files_by_prefix(store_directory(path), "b-");
        check_eq(logs.size(), 1, "B1a branch log: one log file");
        const uint64_t log_before = (uint64_t) fs::file_size(logs[0]);
        check(log_before > 0 && log_before % 192 == 0, "B1a branch log: size is a 192 B multiple");
        check((read_u32_at(logs[0], 4) & 0xffffu) == 2, "B1a branch log: entry version 2 on disk");
        std::vector<uint8_t> first_entry;
        check(slurp(logs[0].string(), first_entry), "B1a branch log: read");
        check_eq(first_entry.size(), log_before, "B1a branch log: read size");
        LogEntryInfo li;
        check(store_log_entry_decode(first_entry, li, e), e.c_str());
        check_eq(li.entry_bytes, 192, "B1a branch log: decoded entry size");
        check_eq(li.seq, 1, "B1a branch log: base is sequence 1");
        check_eq(li.kind, 1, "B1a branch log: base kind");
        check(li.entry_hash != 0, "B1a branch log: entry checksum present");
        std::vector<uint8_t> encoded;
        check(store_log_entry_encode(li, encoded, e), e.c_str());
        check(encoded == first_entry, "B1a branch log: re-encode is byte-identical");

        SavedConversation live = make_image(model, 5, 201, {}, false);
        append_store(path, live, 4, open.base_image_id, open.kv_chain_id, false);
        OpenResult after;
        check(store_open(path, id, false, {}, after, e), e.c_str());
        check(after.store_id == open.store_id, "B1a store_id: stable across append");
        check(after.branch == open.branch, "B1a branch: normal append stays on the same branch");
        check_eq(after.branches.size(), 1, "B1a branch list: still one branch");
        const auto logs_after = files_by_prefix(store_directory(path), "b-");
        check_eq(logs_after.size(), 1, "B1a branch log: append reuses the log");
        const uint64_t log_after = (uint64_t) fs::file_size(logs_after[0]);
        check(log_after > log_before && log_after % 192 == 0, "B1a branch log: append grows by whole v2 entries");
        std::vector<uint8_t> prefix;
        check(slurp(logs_after[0].string(), prefix), "B1a branch log: read after append");
        check(std::equal(first_entry.begin(), first_entry.end(), prefix.begin()), "B1a branch log: old entries unchanged");

        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        make_store(path2, make_image(model, 4, 202, {}, false), 202);
        OpenResult open2;
        check(store_open(path2, id, false, {}, open2, e), e.c_str());
        check(!(open2.store_id == open.store_id), "B1a store_id: different stores have different ids");
        fs::remove_all(dir);
        fs::remove_all(dir2);
    }
    // B1a-2: 192 B TRUNC entry format, parent/fork/POVR fields, checksum rejection.
    {
        LogEntryInfo trunc;
        trunc.kind = 4;  // kTrunc
        trunc.seq = 7;
        trunc.token_start = 0;
        trunc.token_end = 5;
        trunc.first_page = 0;
        trunc.page_count = 2;
        trunc.full_page_chain_hash = 0x1111;
        trunc.kv_chain_id = 0x2222;
        trunc.commit_id = 0x3333;
        trunc.povr_id = {0x44, 0x55};
        trunc.parent_branch = {0x66, 0x77};
        trunc.fork_tokens = 5;
        trunc.prev_hash = 0x8888;
        std::vector<uint8_t> bytes;
        std::string e;
        check(store_log_entry_encode(trunc, bytes, e), e.c_str());
        check_eq(bytes.size(), 192, "B1a TRUNC: 192 B entry");
        check_eq((uint16_t) (bytes[4] | (bytes[5] << 8)), 2, "B1a TRUNC: entry version 2");
        check_eq((uint16_t) (bytes[6] | (bytes[7] << 8)), 4, "B1a TRUNC: kind");
        LogEntryInfo back;
        check(store_log_entry_decode(bytes, back, e), e.c_str());
        check_eq(back.kind, 4, "B1a TRUNC: kind round-trip");
        check_eq(back.token_end, 5, "B1a TRUNC: view end");
        check_eq(back.page_count, 2, "B1a TRUNC: page count");
        check(back.povr_id == trunc.povr_id, "B1a TRUNC: POVR id round-trip");
        check(back.parent_branch == trunc.parent_branch, "B1a TRUNC: parent branch round-trip");
        check_eq(back.fork_tokens, 5, "B1a TRUNC: fork tokens round-trip");
        check_eq(back.entry_bytes, 192, "B1a TRUNC: decoded size");
        check(back.entry_hash != 0, "B1a TRUNC: checksum present");
        std::vector<uint8_t> corrupt = bytes;
        corrupt[100] ^= 0x5a;
        LogEntryInfo bad;
        check(!store_log_entry_decode(corrupt, bad, e), "B1a TRUNC: checksum rejects a modified entry");
        e.clear();
        std::vector<uint8_t> again;
        check(store_log_entry_encode(trunc, again, e), e.c_str());
        check(again == bytes, "B1a TRUNC: encoding is deterministic");
    }
    // B1a-3: page-map coverage, delta append, old-byte immutability, page-hash failure.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 211, {}, false);
        make_store(path, base, 211);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        Snap before = snapshot(store_directory(path), true);
        SavedConversation live = make_image(model, 9, 211, {}, false);
        AppendResult ar;
        append_store(path, live, 6, open.base_image_id, open.kv_chain_id, false, &ar);
        check(ar.kind == AppendKind::appended, "B1a append: kind");
        check_eq(ar.main_first_page, 1, "B1a page map: main first page floor(N/4)");
        check_eq(ar.draft_first_page, 1, "B1a page map: draft first page floor((N-1)/4)");
        check_eq(ar.last_page, 3, "B1a page map: last page ceil(M/4)");
        check(ar.kv_bytes > 0 && ar.segment_count >= 1, "B1a append: delta K/V written");
        check_snapshot_unchanged(before, store_directory(path), "B1a append: old payload untouched");
        restore_check(path, make_image(model, 9, 211, {}, true), "B1a append: head round-trip");

        RestorePlan plan;
        IoStats io;
        SavedConversation got;
        check(store_restore(path, id, 9, true, {}, got, &plan, &io, e), e.c_str());
        std::set<std::pair<uint32_t, uint32_t>> covered;
        for (const auto& p : plan.pages) {
            check(p.page < 3, "B1a page map: no page beyond target");
            covered.insert({p.layer, p.part});
        }
        for (uint32_t layer = 0; layer < model.layers.size(); ++layer) {
            for (uint32_t part = 0; part < 4u; ++part) {
                if (part_bpc(model.layers[layer], (int) part) == 0) continue;
                check(covered.count({layer, part}) != 0, "B1a page map: layer/part coverage");
            }
            if (model.layers[layer].indexed)
                check(covered.count({layer, 4}) != 0, "B1a page map: pooled coverage");
        }
        check(plan.payload_bytes > 0, "B1a page map: plan payload bytes");

        // Corrupt one published segment byte on a copy; restore must fail closed through the page hash.
        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        fs::copy(store_directory(path), store_directory(path2), fs::copy_options::recursive);
        const auto segs = files_by_prefix(store_directory(path2), "s-");
        check(!segs.empty(), "B1a hashes: segment present");
        std::fstream f(segs.back(), std::ios::in | std::ios::out | std::ios::binary);
        check(f.good(), "B1a hashes: open segment");
        char c = 0;
        f.seekg(-1, std::ios::end);
        f.read(&c, 1);
        check(f.good(), "B1a hashes: read last segment byte");
        f.clear();
        f.seekp(-1, std::ios::end);
        c ^= 0x7f;
        f.write(&c, 1);
        f.close();
        SavedConversation corrupt;
        check(!try_restore(path2, live, 9, corrupt, e), "B1a hashes: corrupted segment/page refused");
        fs::remove_all(dir);
        fs::remove_all(dir2);
    }
    // B1-full-1: branch/rewind, TRUNC/POVR, exact fork state, parent bytes unchanged (B-U04/B-U05).
    {
        Model model = tiny_model();
        for (uint64_t D : {3u, 4u, 5u, 4095u, 4096u, 4097u}) {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, D + 3, 301, {}, false, {D});
            make_store(path, base, 301);
            StoreIdentity id = identity_for(base);
            OpenResult open;
            std::string e;
            check(store_open(path, id, false, {}, open, e), e.c_str());
            const StoreId parent_branch = open.branch;
            Snap before = snapshot(store_directory(path), true);

            SavedConversation live = make_image(model, D + 2, 301, {}, false, {D});
            mutate_after(live, D, 1000);
            AppendResult ar;
            const bool branch_ok = append_branch_store(path, live, D, false, {}, true, &ar, e);
            check(branch_ok, e.c_str());
            check(ar.kind == AppendKind::branched, "B-U04 branch kind");
            check_eq(ar.branch_count, 2, "B-U04 branch list grows");
            check_eq(ar.fork_tokens, D, "B-U04 fork tokens");
            check_snapshot_unchanged(before, store_directory(path), "B-U04 parent payload unchanged");
            SavedConversation expected = make_image(model, D + 2, 301, {}, true);
            mutate_after(expected, D, 1000);
            restore_check(path, expected, "B-U04 branch head round-trip");

            OpenResult after;
            check(store_open(path, id, false, {}, after, e), e.c_str());
            check_eq(after.branches.size(), 2, "B-U04 two branches");
            check(after.branch == ar.branch && after.branch == after.branches[after.default_branch_index].id,
                  "B-U04 child is default");
            SavedConversation old_img;
            RestorePlan old_plan;
            IoStats io;
            check(store_restore(path, id, D + 3, true, {}, old_img, &old_plan, &io, e, nullptr, parent_branch),
                  e.c_str());
            compare_image(old_img, make_image(model, D + 3, 301, {}, true), "B-U04 parent branch restores");

            // Metadata-only rewind at the same D; no K/V segment, POVR iff unaligned.
            std::string dir2 = mkdtemp_dir();
            std::string path2 = dir2 + "/chat.bin";
            SavedConversation base2 = make_image(model, D + 3, 311, {}, false, {D});
            make_store(path2, base2, 311);
            StoreIdentity id2 = identity_for(base2);
            SavedConversation rewind_img = make_image(model, D, 311, {}, false, {D});
            AppendResult rr;
            const bool rewind_ok = append_branch_store(path2, rewind_img, D, true, {}, true, &rr, e);
            check(rewind_ok, e.c_str());
            check(rr.kind == AppendKind::truncated, "B-U05 metadata-only rewind kind");
            check_eq(rr.segment_count, 0, "B-U05 no new K/V segment");
            check_eq(rr.kv_bytes, 0, "B-U05 no K/V bytes");
            check_eq(rr.povr_written, D % 4 != 0, "B-U05 POVR only for unaligned D");
            if (rr.povr_written) {
                PovrInfo povr;
                check(store_read_povr(path2, rr.povr_id, povr, e), e.c_str());
                const auto st = state_for(model, {}, D, 311);
                check(povr.rows == st.dead, "B-U05 POVR rows equal the exact state dead");
            }
            SavedConversation rewound;
            RestorePlan rplan;
            const bool rewind_restore = store_restore(path2, id2, D, true, {}, rewound, &rplan, &io, e);
            check(rewind_restore, e.c_str());
            check(rplan.exact_state, "B-U05 exact D state is addressable");
            compare_image(rewound, make_image(model, D, 311, {}, true), "B-U05 rewind restore");
            fs::remove_all(dir);
            fs::remove_all(dir2);
        }
        // D=0 is a base, not a branch; a divergent existing store cannot fork at 0.
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 5, 321, {}, false);
        make_store(path, base, 321);
        SavedConversation other = make_image(model, 5, 322, {}, false);
        for (auto& t : other.live.ids) t += 9000;
        std::string e;
        check(!append_branch_store(path, other, 0, false, {}, true, nullptr, e), "B-U04 D=0 refused on a store");
        check(e.find("new base") != std::string::npos, "B-U04 D=0 reason is base, not branch");
        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        make_store(path2, other, 322);
        OpenResult o2;
        check(store_open(path2, identity_for(other), false, {}, o2, e), e.c_str());
        check_eq(o2.committed_tokens, 5, "B-U04 a fresh store is the D=0 base");
        fs::remove_all(dir);
        fs::remove_all(dir2);
    }
    // B4: drop one branch record (metadata-only), default refusal/new_default, both roots, GC, refcount.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 8, 1101, {}, false, {4});
        make_store(path, base, 1101);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        const StoreId parent = open.branch;
        SavedConversation fork = make_image(model, 10, 1101, {}, false, {4});
        mutate_after(fork, 4, 7000);
        AppendResult ar;
        check(append_branch_store(path, fork, 4, false, {}, true, &ar, e), e.c_str());
        check_eq(ar.branch_count, 2, "B4 drop: two branches");
        // The current default cannot be dropped without naming a new default.
        DropBranchResult dr;
        check(!store_drop_branch(path, id, ar.branch, {}, dr, e), "B4 default branch drop refused");
        check(e.find("BRANCH_DEFAULT_DROP") != std::string::npos, "B4 default drop reason");
        check(store_drop_branch(path, id, ar.branch, DropBranchOptions{parent, true}, dr, e),
              "B4 default drop dry run");
        check(dr.branch_count == 1 && !dr.dropped, "B4 dry run does not change the store");
        // Drop the parent (non-default); its payload/log stay until both head slots move past it.
        std::vector<std::string> logs_before;
        for (const auto& ent : fs::directory_iterator(store_directory(path)))
            if (ent.path().extension() == ".log") logs_before.push_back(ent.path().string());
        check(store_drop_branch(path, id, parent, {}, dr, e), e.c_str());
        check(dr.dropped && dr.branch_count == 1, "B4 parent branch dropped");
        OpenResult after;
        check(store_open(path, id, false, {}, after, e), e.c_str());
        check_eq(after.branches.size(), 1, "B4 branch list has the child only");
        SavedConversation gone;
        check(!store_restore(path, id, 8, true, {}, gone, nullptr, nullptr, e, nullptr, parent),
              "B4 dropped branch is not addressable");
        // Parent log still present in the previous head slot (refcount/root).
        size_t logs_after_drop = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path)))
            if (ent.path().extension() == ".log") ++logs_after_drop;
        check_eq(logs_after_drop, logs_before.size(), "B4 drop leaves the log for the previous root");
        // One more child append moves both head slots past the dropped branch's manifest.
        SavedConversation child = make_image(model, 11, 1101, {}, false, {4});
        mutate_after(child, 4, 7000);
        AppendResult ar2;
        check(append_branch_store(path, child, 11, false, {}, true, &ar2, e), e.c_str());
        GcResult gr;
        GcOptions go;
        check(store_gc(path, id, go, gr, e), e.c_str());
        check(gr.files_deleted > 0, "B4 GC removes the retired log after both slots");
        size_t logs_final = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path)))
            if (ent.path().extension() == ".log") ++logs_final;
        check(logs_final < logs_after_drop, "B4 retired branch log swept");
        SavedConversation restored;
        check(store_restore(path, id, 11, true, {}, restored, nullptr, nullptr, e), e.c_str());
        check(restored.live.ids.size() == 11, "B4 child still restores after GC");
        fs::remove_all(dir);
    }

    // B-G05 S11-S16 at 512k token scale (tiny synthetic layers): fork from A3, truncate, old branch,
    // boundary-page/POVR, drop/refcount.  No full prefix rewrite.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        const uint64_t a3 = 510000, a5 = 512000;
        SavedConversation base = make_image(model, a5, 1301, {}, false, {a3});
        make_store(path, base, 1301);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        const StoreId parent = open.branch;
        Snap before = snapshot(store_directory(path), true);
        const uint64_t base_bytes = snapshot_bytes(store_directory(path));
        // S11: fork at A3 with 512 new tokens; only the suffix + metadata are written.
        SavedConversation fork = make_image(model, a3 + 512, 1301, {}, false, {a3});
        mutate_after(fork, a3, 1000);
        AppendResult ar;
        check(append_branch_store(path, fork, a3, false, {}, true, &ar, e), e.c_str());
        check(ar.kind == AppendKind::branched && ar.fork_tokens == a3, "B-G05 S11 fork kind/point");
        check(ar.kv_bytes < (base_bytes / 20), "B-G05 S11 writes only the 512-token suffix");
        check_snapshot_unchanged(before, store_directory(path), "B-G05 S11 old A4/A5 bytes unchanged");
        SavedConversation child;
        check(store_restore(path, id, a3 + 512, true, {}, child, nullptr, nullptr, e), e.c_str());
        check(child.live.ids.size() == a3 + 512, "B-G05 S11 child restores");
        // S13: the old branch still restores its 512k head.
        SavedConversation old;
        RestorePlan old_plan;
        check(store_restore(path, id, a5, true, {}, old, &old_plan, nullptr, e, nullptr, parent), e.c_str());
        check_eq(old_plan.restore_tokens, a5, "B-G05 S13 old branch head");
        // S15: an unaligned metadata-only rewind is metadata + POVR; both branches restore.
        {
            const uint64_t d = a3 + 1;
            SavedConversation rw = make_image(model, d, 1301, {}, false, {d});
            mutate_after(rw, a3, 1000);
            for (auto& c : rw.checkpoints)
                for (auto& t : c.ids) if (t >= (int32_t) (1000 + a3)) t += 1000;
            AppendResult rr;
            check(append_branch_store(path, rw, d, true, {}, true, &rr, e), e.c_str());
            check(rr.kind == AppendKind::truncated && rr.kv_bytes == 0, "B-G05 S15 metadata-only rewind");
            check(rr.povr_written, "B-G05 S15 POVR at unaligned D");
            PovrInfo povr;
            check(store_read_povr(path, rr.povr_id, povr, e), e.c_str());
            check(povr.rows == state_for(model, {}, d, 1301).dead, "B-G05 S15 POVR equals dead");
            SavedConversation ro;
            check(store_restore(path, id, d, true, {}, ro, nullptr, nullptr, e), e.c_str());
            check(ro.live.ids.size() == d, "B-G05 S15 rewind restores");
        }
        // S12: truncate to A3; metadata-only, no K/V.
        SavedConversation trunc = make_image(model, a3, 1301, {}, false, {a3});
        AppendResult tr;
        check(append_branch_store(path, trunc, a3, true, {}, true, &tr, e), e.c_str());
        check(tr.kind == AppendKind::truncated && tr.kv_bytes == 0 && tr.segment_count == 0,
              "B-G05 S12 truncate writes no K/V");
        // S16: drop the fork branch; the parent and other branches still restore; shared base survives.
        DropBranchResult dr;
        check(store_drop_branch(path, id, ar.branch, {}, dr, e), e.c_str());
        OpenResult after_drop;
        check(store_open(path, id, false, {}, after_drop, e), e.c_str());
        check(after_drop.branches.size() >= 2, "B-G05 S16 fork branch dropped");
        SavedConversation old2;
        check(store_restore(path, id, a5, true, {}, old2, nullptr, nullptr, e, nullptr, parent), e.c_str());
        check(old2.live.ids.size() == a5, "B-G05 S16 parent survives the drop");
        GcOptions go;
        GcResult gr;
        check(store_gc(path, id, go, gr, e), e.c_str());
        check(snapshot_bytes(store_directory(path)) > 0, "B-G05 S16 store remains after GC");
        fs::remove_all(dir);
    }

    // B1-full-2: head policy (exact/balanced/kv_only/pinned) and provenance chain (B-U06/B-U07/B-U26/B-U27/B-U29).
    {
        Model model = tiny_model();
        auto append_policy = [&](const std::string& path, const SavedConversation& img, StatePolicy policy,
                                 const std::vector<uint64_t>& pins, const StoreProvenance* prov, bool exact_check,
                                 uint64_t base_id, uint64_t kv, AppendResult& ar, std::string& err) {
            std::vector<SessionKvSource> sources;
            if (!store_image_sources(img, sources, err)) return false;
            AppendInput in;
            in.meta = &img;
            in.kv = &sources;
            in.live_tokens = img.live.ids.size();
            in.include_state = policy != StatePolicy::kv_only;
            in.state_policy = policy;
            in.pin_tokens = pins;
            in.exact_prefix_check = exact_check;
            in.base_image_id = base_id;
            in.kv_chain_id = kv;
            if (prov) in.provenance = *prov;
            AppendOptions opt;
            return store_append(path, identity_for(img), in, opt, ar, err);
        };
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 8, 401, {}, false, {4});
        make_store(path, base, 401);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        StoreProvenance prov0 = provenance_from(open);
        check(prov0.proves_prefix(), "B-U07 provenance from open proves the prefix");
        check(!prov0.chain.empty() && prov0.chain.back().tokens == 8, "B-U07 chain contains the head");

        SavedConversation live9 = make_image(model, 9, 401, {}, false, {4, 8});
        AppendResult exact_ar;
        const bool exact_append_ok = append_policy(path, live9, StatePolicy::exact, {4}, &prov0, false, 0, 0,
                                                   exact_ar, e);
        check(exact_append_ok, e.c_str());
        check(!exact_ar.head_demoted, "B-U06 exact head never demoted");
        check_eq(exact_ar.prefix_bytes_checked, 0, "B-U07 provenance append reads no prefix");
        check(store_open(path, id, false, {}, open, e), e.c_str());
        const CheckpointInfo* pinned = ckpt_at(open, 4);
        const CheckpointInfo* head9 = ckpt_at(open, 9);
        check(pinned && pinned->has_state && (pinned->flags & 2), "B-U06 pinned checkpoint preserved");
        check(head9 && head9->has_state, "B-U06 exact head state present");

        SavedConversation live10 = make_image(model, 10, 401, {}, false, {4, 8, 9});
        StoreProvenance prov9 = provenance_from(open);
        AppendResult kv_ar;
        check(append_policy(path, live10, StatePolicy::kv_only, {}, &prov9, false, 0, 0, kv_ar, e), e.c_str());
        check(kv_ar.head_demoted, "B-U06 kv_only head explicitly demoted");
        check_eq(kv_ar.state_bytes, 0, "B-U06 kv_only writes no head state");
        check_eq(kv_ar.anchor_tokens, 9, "B-U06 kv_only anchor is the previous head");
        check(store_open(path, id, false, {}, open, e), e.c_str());
        check(open.branches[open.default_branch_index].head_demoted, "B-U26 manifest head_demoted");
        check_eq(open.branches[open.default_branch_index].anchor_tokens, 9, "B-U26 manifest anchor");
        SavedConversation cold;
        RestorePlan cold_plan;
        IoStats io;
        check(store_restore(path, id, 10, false, {}, cold, &cold_plan, &io, e), e.c_str());
        check_eq(cold_plan.restore_tokens, 9, "B-U06 demoted head restores at anchor");
        check(!cold_plan.exact_state && cold_plan.checkpoint_demoted, "B-U06 demoted head is not exact");
        check_eq(cold.live.ids.size(), 9, "B-U06 cold image is the anchor prefix");
        check(store_open(path, id, false, {}, open, e), e.c_str());
        check(ckpt_at(open, 4) && ckpt_at(open, 4)->has_state, "B-U06 pinned survives later demotion");

        // balanced: a tiny prefix cannot justify a full state -> explicit head_demoted + anchor.
        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        SavedConversation base2 = make_image(model, 8, 402, {}, false, {4});
        make_store(path2, base2, 402);
        StoreIdentity id2 = identity_for(base2);
        OpenResult open2;
        check(store_open(path2, id2, false, {}, open2, e), e.c_str());
        StoreProvenance prov2 = provenance_from(open2);
        SavedConversation live9b = make_image(model, 9, 402, {}, false, {4, 8});
        AppendResult bal_ar;
        check(append_policy(path2, live9b, StatePolicy::balanced, {}, &prov2, false, 0, 0, bal_ar, e), e.c_str());
        check(bal_ar.head_demoted, "B-U06 balanced tiny turn demotes the head explicitly");
        check_eq(bal_ar.anchor_tokens, 8, "B-U06 balanced anchor is the previous head");

        // A base AppendResult carries enough identity for the next live_store append.
        {
            std::string dirb = mkdtemp_dir();
            std::string pathb = dirb + "/chat.bin";
            SavedConversation bb = make_image(model, 6, 406, {}, false, {4});
            AppendResult bar;
            make_store(pathb, bb, 406, &bar);
            StoreProvenance bp;
            bp.store_id = bar.store_id;
            bp.base_image_id = bar.commit_id;
            bp.head_tokens = bar.head_tokens;
            bp.head_kv_chain_id = bar.kv_chain_id;
            bp.first_dirty = bar.head_tokens;
            SavedConversation bl = make_image(model, 7, 406, {}, false, {4, 6});
            AppendResult bnext;
            check(append_policy(pathb, bl, StatePolicy::exact, {}, &bp, false, 0, 0, bnext, e), e.c_str());
            check_eq(bnext.prefix_bytes_checked, 0, "B-U29 base provenance needs no prefix read");
            fs::remove_all(dirb);
        }

        // balanced worth-it case on a larger prefix writes the head state.
        {
            Model big = prod_model();
            std::string dirb = mkdtemp_dir();
            std::string pathb = dirb + "/chat.bin";
            SavedConversation bb = make_image(big, 100, 405, {}, false, {50});
            make_store(pathb, bb, 405);
            StoreIdentity ib = identity_for(bb);
            OpenResult ob;
            check(store_open(pathb, ib, false, {}, ob, e), e.c_str());
            StoreProvenance pb = provenance_from(ob);
            SavedConversation lb = make_image(big, 101, 405, {}, false, {50, 100});
            AppendResult bar;
            check(append_policy(pathb, lb, StatePolicy::balanced, {}, &pb, false, 0, 0, bar, e), e.c_str());
            check(!bar.head_demoted, "B-U06 balanced worth-it turn keeps the head exact");
            fs::remove_all(dirb);
        }

        // Provenance from another store with equal tokens is refused; exact check is the explicit fallback.
        std::string dir3 = mkdtemp_dir();
        std::string path3 = dir3 + "/chat.bin";
        SavedConversation other = make_image(model, 8, 401, {}, false, {4});  // same ids, different store_id
        make_store(path3, other, 401);
        OpenResult other_open;
        check(store_open(path3, identity_for(other), false, {}, other_open, e), e.c_str());
        check(!(other_open.store_id == open.store_id), "B-U07 token-equal stores have different store_ids");
        AppendResult refused;
        SavedConversation owner_live = make_image(model, 9, 401, {}, false, {4, 8});
        StoreProvenance other_prov = provenance_from(other_open);
        check(!append_policy(path, owner_live, StatePolicy::exact, {}, &other_prov, false, 0, 0, refused, e),
              "B-U07 provenance from another store refused");
        check(e.find("APPEND_STORE_ID_MISMATCH") != std::string::npos, "B-U07 store_id mismatch reason");
        SavedConversation owner_live10 = make_image(model, 10, 401, {}, false, {4, 8, 9});
        AppendResult exact_check;
        check(append_policy(path, owner_live10, StatePolicy::exact, {}, nullptr, true, 0, 0, exact_check, e),
              e.c_str());
        check(exact_check.prefix_bytes_checked > 0, "B-U07 exact check fallback reads the prefix");

        // live_store update: the next append uses the new head chain and does not branch.
        OpenResult after_append;
        check(store_open(path, id, false, {}, after_append, e), e.c_str());
        StoreProvenance prov_next = provenance_from(after_append);
        SavedConversation live10b = make_image(model, 11, 401, {}, false, {4, 8, 9, 10});
        AppendResult next_ar;
        check(append_policy(path, live10b, StatePolicy::exact, {}, &prov_next, false, 0, 0, next_ar, e), e.c_str());
        check(next_ar.kind != AppendKind::branched && next_ar.kind != AppendKind::truncated,
              "B-U29 updated live provenance appends instead of branching");
        check_eq(next_ar.prefix_bytes_checked, 0, "B-U29 next append reads no prefix");

        // Restored at T < N: the next park must branch at T, not append to the N head.
        std::string dir_old = mkdtemp_dir();
        std::string path_old = dir_old + "/chat.bin";
        SavedConversation base_old = make_image(model, 8, 404, {}, false, {4});
        make_store(path_old, base_old, 404);
        StoreIdentity id_old = identity_for(base_old);
        RestorePlan plan_old;
        check(store_plan_restore(path_old, id_old, 4, {}, plan_old, e), e.c_str());
        SavedConversation at4;
        check(store_restore_plan(plan_old, {}, at4, nullptr, e), e.c_str());
        StoreProvenance old_prov;
        old_prov.store_id = plan_old.store_id;
        old_prov.base_image_id = plan_old.base_image_id;
        old_prov.head_tokens = plan_old.restore_tokens;
        old_prov.head_kv_chain_id = plan_old.kv_chain_id;
        old_prov.first_dirty = plan_old.restore_tokens;
        old_prov.chain = plan_old.chain;
        SavedConversation live_old = make_image(model, 6, 404, {}, false, {4});
        AppendInput oin;
        std::vector<SessionKvSource> osrc;
        check(store_image_sources(live_old, osrc, e), e.c_str());
        oin.meta = &live_old; oin.kv = &osrc; oin.live_tokens = 6;
        oin.allow_branch = true; oin.provenance = old_prov; oin.include_state = true;
        AppendOptions oopt;
        AppendResult oar;
        check(store_append(path_old, id_old, oin, oopt, oar, e), e.c_str());
        check(oar.kind == AppendKind::branched && oar.fork_tokens == 4,
              "B-U07 restored-at-T park branches at T");
        fs::remove_all(dir_old);

        // Branch proof at D from chain[D]/fork_kv_chain_id, no exact check.
        std::string dir4 = mkdtemp_dir();
        std::string path4 = dir4 + "/chat.bin";
        SavedConversation base4 = make_image(model, 8, 403, {}, false, {4});
        make_store(path4, base4, 403);
        StoreIdentity id4 = identity_for(base4);
        OpenResult open4;
        check(store_open(path4, id4, false, {}, open4, e), e.c_str());
        StoreProvenance prov4 = provenance_from(open4);
        uint64_t chain4 = 0;
        for (const auto& c : prov4.chain) if (c.tokens == 4) chain4 = c.kv_chain_id;
        check(chain4 != 0, "B-U27 provenance has chain[4]");
        SavedConversation fork = make_image(model, 7, 403, {}, false, {4});
        mutate_after(fork, 4, 3000);
        std::vector<SessionKvSource> fsources;
        check(store_image_sources(fork, fsources, e), e.c_str());
        AppendInput fin;
        fin.meta = &fork;
        fin.kv = &fsources;
        fin.live_tokens = fork.live.ids.size();
        fin.allow_branch = true;
        fin.fork_at = 4;
        fin.fork_kv_chain_id = chain4;
        fin.provenance = prov4;
        fin.include_state = true;
        AppendOptions fopt;
        AppendResult far;
        check(store_append(path4, id4, fin, fopt, far, e), e.c_str());
        check_eq(far.prefix_bytes_checked, 0, "B-U27 branch proof uses chain[D], not a prefix read");
        fin.fork_kv_chain_id = chain4 ^ 1;
        fin.provenance = {};
        check(!store_append(path4, id4, fin, fopt, far, e), "B-U27 wrong fork_kv_chain_id refused");
        fs::remove_all(dir);
        fs::remove_all(dir2);
        fs::remove_all(dir3);
        fs::remove_all(dir4);
    }
    // B1-full-3: plan-owned fds, foreign identity/quarantine, sidecar store_id, capacity delta (B-U10/B-U24/B-U28/B-U30).
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 501, {}, false, {4});
        make_store(path, base, 501);
        StoreIdentity id = identity_for(base);
        std::string e;
        RestorePlan plan;
        check(store_plan_restore(path, id, 6, {}, plan, e), e.c_str());
        check(!plan.fds.empty(), "B-U24 plan owns fds");
        const uint32_t fd_count = (uint32_t) plan.fds.size();
        const std::string victim = plan.fds[0].name;
        check(!victim.empty(), "B-U24 planned file name");
        check(::unlink((store_directory(path) + "/" + victim).c_str()) == 0, "B-U24 unlink planned name");
        SavedConversation from_fds;
        IoStats io;
        check(store_restore_plan(plan, {}, from_fds, &io, e), e.c_str());
        compare_image(from_fds, make_image(model, 6, 501, {}, true), "B-U24 restore from plan fds after unlink");
        check_eq(fd_count, plan.fds.size(), "B-U24 fd set stable");

        // Append classification: richer store is skipped, equal is a no-op, divergence needs a branch.
        std::string dir_cls = mkdtemp_dir();
        std::string path_cls = dir_cls + "/chat.bin";
        SavedConversation cls_base = make_image(model, 6, 501, {}, false, {4});
        make_store(path_cls, cls_base, 501);
        StoreIdentity id_cls = identity_for(cls_base);
        OpenResult open;
        check(store_open(path_cls, id_cls, false, {}, open, e), e.c_str());
        AppendResult richer_ar;
        SavedConversation shorter = make_image(model, 4, 501, {}, false);
        append_store(path_cls, shorter, 6, open.base_image_id, open.kv_chain_id, false, &richer_ar);
        check(richer_ar.kind == AppendKind::richer, "B-U13 richer store is skipped");
        SavedConversation equal = make_image(model, 6, 501, {}, false);
        AppendResult equal_ar;
        append_store(path_cls, equal, 6, open.base_image_id, open.kv_chain_id, false, &equal_ar);
        check(equal_ar.kind == AppendKind::noop, "B-U13 equal head is a no-op");
        SavedConversation divergent = make_image(model, 8, 501, {}, false, {4});
        mutate_after(divergent, 2, 7000);
        std::string div_err;
        check(!try_append(path_cls, divergent, 6, open.base_image_id, open.kv_chain_id, true, div_err, nullptr),
              "B-U13 divergence without allow_branch is refused");
        check(div_err.find("allow_branch") != std::string::npos, "B-U13 divergence reason");
        fs::remove_all(dir_cls);

        // Foreign identity: a structurally valid store owned by another identity is preserved, not corrupt.
        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        make_store(path2, make_image(model, 6, 502, {}, false), 502);
        SessionFileIdentity foreign_files;
        foreign_files.model = 0xDEADBEEF;
        foreign_files.config = 0xFEEDFACE;
        StoreIdentity foreign_id = store_identity_for(make_image(model, 6, 502, {}, false), foreign_files);
        OpenResult foreign_open;
        StoreStatus foreign_status;
        check(!store_open(path2, foreign_id, false, {}, foreign_open, e, &foreign_status),
              "B-U28 foreign identity open is not own");
        check(foreign_status.foreign_identity && foreign_open.foreign_identity, "B-U28 foreign identity flagged");
        check(fs::exists(store_directory(path2)), "B-U28 valid foreign store preserved");
        StoreProbe probe;
        check(store_probe(path2, probe, e), e.c_str());
        check(probe.exists && !probe.corrupt && !probe.store_id.zero(), "B-U28 store probe finds a valid store");

        // Sidecar store_id is the authority; a mismatched sidecar is quarantined, the store is untouched.
        const std::string sidecar = store_directory(path2) + ".meta";
        SidecarV2 sc;
        sc.store_id = probe.store_id;
        sc.head_tokens = 6;
        sc.branch = {1, 2};
        check(sidecar_write(sidecar, sc, e), e.c_str());
        SidecarV2 back;
        check(sidecar_read(sidecar, back, e), e.c_str());
        check(back.store_id == probe.store_id, "B-U31 sidecar store_id round-trip");
        check(sidecar_validate_store(path2, sidecar, back, e), e.c_str());
        sc.store_id = {0xBAD, 0xBEEF};
        check(sidecar_write(sidecar, sc, e), e.c_str());
        check(!sidecar_validate_store(path2, sidecar, back, e), "B-U31 mismatched sidecar refused");
        check(e.find("SIDECAR_STORE_ID_MISMATCH") != std::string::npos, "B-U31 sidecar mismatch reason");
        check(!fs::exists(sidecar), "B-U31 mismatched sidecar quarantined");
        check(fs::exists(store_directory(path2)), "B-U31 store untouched by sidecar mismatch");

        // Corrupt store: probe corrupt, quarantine renames it and never deletes.
        std::string dir3 = mkdtemp_dir();
        std::string path3 = dir3 + "/chat.bin";
        make_store(path3, make_image(model, 4, 503, {}, false), 503);
        const std::string head3 = store_directory(path3) + "/head";
        check(::truncate(head3.c_str(), 128) == 0, "B-U28 truncate head");
        StoreProbe corrupt;
        check(store_probe(path3, corrupt, e), e.c_str());
        check(corrupt.exists && corrupt.corrupt, "B-U28 corrupt store flagged");
        std::string quarantined;
        check(store_quarantine(path3, "test corrupt", quarantined, e), e.c_str());
        check(!fs::exists(store_directory(path3)) && fs::exists(quarantined), "B-U28 corrupt store quarantined");

        // Capacity delta: a delta that cannot fit is refused before a new head, old head intact.
        std::string dir4 = mkdtemp_dir();
        std::string path4 = dir4 + "/chat.bin";
        SavedConversation base4 = make_image(model, 6, 504, {}, false, {4});
        make_store(path4, base4, 504);
        StoreIdentity id4 = identity_for(base4);
        OpenResult open4;
        check(store_open(path4, id4, false, {}, open4, e), e.c_str());
        Usage u;
        check(store_usage(path4, id4, u, e), e.c_str());
        SavedConversation live4 = make_image(model, 20, 504, {}, false, {4});
        std::vector<SessionKvSource> sources4;
        check(store_image_sources(live4, sources4, e), e.c_str());
        AppendInput cin;
        cin.meta = &live4; cin.kv = &sources4; cin.live_tokens = live4.live.ids.size();
        cin.unchanged_tokens = 6; cin.base_image_id = open4.base_image_id; cin.kv_chain_id = open4.kv_chain_id;
        cin.include_state = true;
        AppendOptions copt;
        copt.capacity_bytes = u.physical_bytes + 1024;
        AppendResult car;
        check(!store_append(path4, id4, cin, copt, car, e), "B-U30 append over capacity refused");
        check(e.find("capacity") != std::string::npos, "B-U30 capacity reason");
        OpenResult after4;
        check(store_open(path4, id4, false, {}, after4, e), e.c_str());
        check_eq(after4.committed_tokens, 6, "B-U30 old head intact after capacity refusal");

        fs::remove_all(dir);
        fs::remove_all(dir2);
        fs::remove_all(dir3);
        fs::remove_all(dir4);
    }
    // B1-full-4: v1 128 B -> v2 192 B write upgrade, retired branch, version-aware GC (B-U25/B-M07).
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 601, {}, false, {4});
        make_store(path, base, 601);
        StoreIdentity id = identity_for(base);
        std::string e;
        OpenResult v2open;
        check(store_open(path, id, false, {}, v2open, e), e.c_str());
        Snap payload_before = snapshot(store_directory(path), true);
        check(store_downgrade_to_v1_for_test(path, id, e), e.c_str());
        OpenResult v1open;
        check(store_open(path, id, false, {}, v1open, e), e.c_str());
        check_eq(v1open.manifest_version, 1, "B-U25 downgraded manifest is v1");
        check_eq(v1open.branches.size(), 1, "B-U25 v1 implicit branch");
        check_eq(v1open.branches[0].log_entry_bytes, 128, "B-U25 v1 log is 128 B");
        SavedConversation live = make_image(model, 8, 601, {}, false, {4, 6});
        append_store(path, live, 6, v1open.base_image_id, v1open.kv_chain_id, false);
        OpenResult up;
        check(store_open(path, id, false, {}, up, e), e.c_str());
        check_eq(up.manifest_version, 2, "B-U25 upgrade writes manifest v2");
        check_eq(up.branches.size(), 2, "B-U25 retired v1 branch + new v2 branch");
        uint32_t v1branches = 0, v2branches = 0;
        for (const auto& b : up.branches) {
            if (b.log_entry_bytes == 128) ++v1branches;
            if (b.log_entry_bytes == 192) ++v2branches;
        }
        check_eq(v1branches, 1, "B-U25 retired branch log_entry_bytes=128");
        check_eq(v2branches, 1, "B-U25 new branch log_entry_bytes=192");
        check_snapshot_unchanged(payload_before, store_directory(path), "B-U25 upgrade rewrites no payload");
        restore_check(path, make_image(model, 8, 601, {}, true), "B-U25 upgraded head restore");
        // The retired v1 branch still restores.
        SavedConversation old;
        StoreId old_id;
        for (const auto& b : up.branches) if (b.log_entry_bytes == 128) old_id = b.id;
        RestorePlan old_plan;
        IoStats io;
        check(store_restore(path, id, 6, true, {}, old, &old_plan, &io, e, nullptr, old_id), e.c_str());
        compare_image(old, make_image(model, 6, 601, {}, true), "B-U25 retired v1 branch restores");

        // Version-aware GC parses both 128/192 B roots and deletes nothing reachable.
        GcResult gc;
        check(store_gc(path, id, {}, gc, e), e.c_str());
        check(!gc.skipped, "B-U25 GC parses both root versions");
        OpenResult after_gc;
        check(store_open(path, id, false, {}, after_gc, e), e.c_str());
        restore_check(path, make_image(model, 8, 601, {}, true), "B-U25 GC keeps the v2 head");

        // A torn root aborts GC with no unlink.
        const auto manifests = files_by_prefix(store_directory(path), "manifest.");
        std::vector<uint8_t> keep;
        check(slurp(manifests.back().string(), keep), "B-U20 read manifest for tear");
        {
            std::ofstream f(manifests.back(), std::ios::binary | std::ios::trunc);
            std::vector<uint8_t> junk(keep.size(), 0xAA);
            f.write((char*) junk.data(), junk.size());
        }
        GcResult aborted;
        check(store_gc(path, id, {}, aborted, e), e.c_str());
        check(aborted.skipped && aborted.files_deleted == 0, "B-U20 GC aborts on a root parse failure");
        {
            std::ofstream f(manifests.back(), std::ios::binary | std::ios::trunc);
            f.write((char*) keep.data(), keep.size());
        }
        fs::remove_all(dir);
    }
    // B1-full-5: .wlock writer intent, reader progress, second writer/GC wait, stale intent (B-U23/B-U18).
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 701, {}, false, {4});
        make_store(path, base, 701);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        // Stale intent from a crashed writer is replaced by the next writer.
        {
            std::ofstream f(store_directory(path) + "/intent", std::ios::binary | std::ios::trunc);
            f << "stale";
        }
        SavedConversation live = make_image(model, 30, 701, {}, false, {4, 6});
        std::vector<SessionKvSource> sources;
        check(store_image_sources(live, sources, e), e.c_str());
        AppendInput in;
        in.meta = &live;
        in.kv = &sources;
        in.live_tokens = live.live.ids.size();
        in.unchanged_tokens = 6;
        in.base_image_id = open.base_image_id;
        in.kv_chain_id = open.kv_chain_id;
        in.include_state = true;
        std::atomic<bool> payload_started{false};
        std::atomic<bool> release_payload{false};
        std::atomic<int> writer_rc{-1};
        std::string writer_err;
        AppendOptions opt;
        opt.fault = [&](const char* step) -> int {
            if (std::string(step) == "payload_done") {
                payload_started.store(true);
                while (!release_payload.load()) ::usleep(1000);
            }
            return 0;
        };
        std::thread writer([&] {
            AppendResult ar;
            writer_rc.store(store_append(path, id, in, opt, ar, writer_err) ? 1 : 0);
        });
        for (int i = 0; i < 5000 && !payload_started.load(); ++i) ::usleep(1000);
        check(payload_started.load(), "B-U23 writer reached the payload phase");

        // A reader plan/restore of the old head proceeds while the writer holds .wlock.
        RestorePlan reader_plan;
        check(store_plan_restore(path, id, 6, {}, reader_plan, e), e.c_str());
        check_eq(reader_plan.restore_tokens, 6, "B-U23 reader sees the old head during payload");

        // A second writer is refused by the bounded .wlock wait, not by a data-lock deadlock.
        AppendOptions busy_opt;
        busy_opt.wlock_timeout_ms = 50;
        AppendResult busy_ar;
        StoreStatus busy_status;
        std::string busy_err;
        check(!store_append(path, id, in, busy_opt, busy_ar, busy_err, &busy_status),
              "B-U23 second writer is refused while .wlock is held");
        check(busy_status.writer_busy, "B-U23 second writer reports WRITER_BUSY");
        AppendOptions zero_opt;
        zero_opt.wlock_timeout_ms = 0;
        AppendResult zero_ar;
        StoreStatus zero_status;
        std::string zero_err;
        check(!store_append(path, id, in, zero_opt, zero_ar, zero_err, &zero_status),
              "B-U23 wlock_timeout_ms=0 is non-blocking");
        check(zero_status.writer_busy, "B-U23 zero-timeout reports WRITER_BUSY");

        // GC waits for the writer-intent token (it must not finish while payload is paused).
        std::atomic<bool> gc_done{false};
        std::atomic<int> gc_rc{-1};
        GcResult gc;
        std::string gc_err;
        std::thread gc_thread([&] {
            gc_rc.store(store_gc(path, id, {}, gc, gc_err) ? 1 : 0);
            gc_done.store(true);
        });
        ::usleep(50000);
        check(!gc_done.load(), "B-U23 GC waits for the payload+commit");
        release_payload.store(true);
        writer.join();
        gc_thread.join();
        check_eq(writer_rc.load(), 1, "B-U23 writer commits");
        check_eq(gc_rc.load(), 1, "B-U23 GC completes after the writer");
        check(!gc.skipped, "B-U23 GC roots parse after the writer");
        restore_check(path, make_image(model, 30, 701, {}, true), "B-U23 writer head restore");
        check(fs::exists(store_directory(path) + "/intent"), "B-U23 intent file present after commit");
        fs::remove_all(dir);
    }
    // B1-full-6: multi-branch GC/shared payload, branch capacity, branch/POVR fault matrix (B-U09/B-U18/B-U30).
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 8, 801, {}, false, {4});
        make_store(path, base, 801);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        const StoreId parent = open.branch;
        SavedConversation live = make_image(model, 7, 801, {}, false, {4});
        mutate_after(live, 4, 2000);
        AppendResult ar;
        check(append_branch_store(path, live, 4, false, {}, true, &ar, e), e.c_str());
        // An orphan state and POVR are swept; the shared parent payload stays.
        {
            std::ofstream f(store_directory(path) + "/st-0000000000000001-0000000000000001.state", std::ios::binary);
            f << "orphan";
            std::ofstream p(store_directory(path) + "/p-0000000000000001-0000000000000001.povr", std::ios::binary);
            p << "orphan";
        }
        GcOptions gfail_opt;
        gfail_opt.fault = [](const char* step) -> int { return std::string(step) == "gc_unlink" ? EIO : 0; };
        GcResult gfail;
        check(!store_gc(path, id, gfail_opt, gfail, e), "B-U18 injected gc_unlink fails");
        check(fs::exists(store_directory(path) + "/st-0000000000000001-0000000000000001.state") ||
                  fs::exists(store_directory(path) + "/p-0000000000000001-0000000000000001.povr"),
              "B-U18 GC failure leaves an orphan for the next pass");
        GcResult gc;
        check(store_gc(path, id, {}, gc, e), e.c_str());
        check(!gc.skipped && gc.files_deleted >= 2, "B-U09 GC sweeps orphan state/POVR");
        Usage gu;
        check(store_usage(path, id, gu, e), e.c_str());
        check_eq(gu.orphan_bytes, 0, "B-U10 usage orphan bytes after GC");
        check(gu.reachable_bytes > 0 && gu.physical_bytes >= gu.reachable_bytes, "B-U10 usage physical/reachable");
        SavedConversation old;
        RestorePlan old_plan;
        IoStats io;
        check(store_restore(path, id, 8, true, {}, old, &old_plan, &io, e, nullptr, parent), e.c_str());
        compare_image(old, make_image(model, 8, 801, {}, true), "B-U09 shared parent payload survives GC");
        SavedConversation child;
        check(store_restore(path, id, 7, true, {}, child, &old_plan, &io, e), e.c_str());
        check_eq(child.live.ids.size(), 7, "B-U09 child survives GC");

        // TRUNC inside TRUNC: a child of a TRUNC view resolves the underlying entries and both restore.
        {
            std::string td = mkdtemp_dir();
            std::string tp = td + "/chat.bin";
            SavedConversation tb = make_image(model, 8, 805, {}, false, {4});
            make_store(tp, tb, 805);
            StoreIdentity tid = identity_for(tb);
            SavedConversation t1 = make_image(model, 7, 805, {}, false, {4, 5});
            mutate_after(t1, 4, 4000);
            AppendResult ta;
            check(append_branch_store(tp, t1, 4, false, {}, true, &ta, e), e.c_str());
            SavedConversation t2 = make_image(model, 6, 805, {}, false, {5});
            mutate_after(t2, 5, 5000);
            AppendResult tb_ar;
            check(append_branch_store(tp, t2, 5, false, {}, true, &tb_ar, e), e.c_str());
            check_eq(tb_ar.branch_count, 3, "B-U03 TRUNC inside TRUNC branch count");
            SavedConversation child1;
            RestorePlan tp_plan;
            IoStats tio;
            check(store_restore(tp, tid, 7, true, {}, child1, &tp_plan, &tio, e, nullptr, ta.branch), e.c_str());
            SavedConversation expect1 = make_image(model, 7, 805, {}, true);
            mutate_after(expect1, 4, 4000);
            compare_image(child1, expect1, "B-U03 first TRUNC branch restores");
            SavedConversation child2;
            check(store_restore(tp, tid, 6, true, {}, child2, &tp_plan, &tio, e), e.c_str());
            SavedConversation expect2 = make_image(model, 6, 805, {}, true);
            mutate_after(expect2, 5, 5000);
            compare_image(child2, expect2, "B-U03 nested TRUNC branch restores");
            fs::remove_all(td);
        }

        // Branch capacity includes the copied parent log and is refused before the child log is published.
        std::string dir2 = mkdtemp_dir();
        std::string path2 = dir2 + "/chat.bin";
        SavedConversation b2 = make_image(model, 4, 802, {}, false);
        make_store(path2, b2, 802);
        StoreIdentity id2 = identity_for(b2);
        OpenResult o2;
        check(store_open(path2, id2, false, {}, o2, e), e.c_str());
        for (uint64_t t = 5; t <= 24; ++t) {
            SavedConversation step = make_image(model, t, 802, {}, false);
            std::vector<SessionKvSource> ss;
            check(store_image_sources(step, ss, e), e.c_str());
            AppendInput ai;
            ai.meta = &step; ai.kv = &ss; ai.live_tokens = t;
            ai.unchanged_tokens = t - 1; ai.base_image_id = o2.head_commit_id; ai.kv_chain_id = o2.kv_chain_id;
            ai.include_state = true;
            AppendOptions ao;
            ao.max_segment_pages = 1;
            AppendResult aa;
            check(store_append(path2, id2, ai, ao, aa, e), e.c_str());
            check(store_open(path2, id2, false, {}, o2, e), e.c_str());
        }
        Usage u2;
        check(store_usage(path2, id2, u2, e), e.c_str());
        const uint64_t files_before = files_by_prefix(store_directory(path2), "b-").size();
        SavedConversation rewind = make_image(model, 4, 802, {}, false, {4});
        std::vector<SessionKvSource> rs;
        check(store_image_sources(rewind, rs, e), e.c_str());
        AppendInput rin;
        rin.meta = &rewind; rin.kv = &rs; rin.live_tokens = 4;
        rin.allow_branch = true; rin.fork_at = 4; rin.rewind = true; rin.exact_prefix_check = true;
        rin.exact_state_at_fork = {}; rin.include_state = true;
        AppendOptions ropt;
        ropt.capacity_bytes = u2.physical_bytes + 100;
        AppendResult rar;
        check(!store_append(path2, id2, rin, ropt, rar, e), "B-U30 branch log copy over capacity refused");
        check(e.find("capacity") != std::string::npos, "B-U30 branch capacity reason");
        check_eq(files_by_prefix(store_directory(path2), "b-").size(), files_before,
                 "B-U30 no child log published on refusal");

        // Fault matrix: every branch/POVR/log/manifest/head failure leaves the old head readable.
        for (const char* step : {"povr_write", "povr_fsync", "povr_publish", "log_append", "log_fsync",
                                 "manifest_write", "manifest_fsync", "manifest_publish"}) {
            std::string fd = mkdtemp_dir();
            std::string fp = fd + "/chat.bin";
            SavedConversation fb = make_image(model, 6, 810, {}, false, {3});
            make_store(fp, fb, 810);
            StoreIdentity fid = identity_for(fb);
            OpenResult fo;
            check(store_open(fp, fid, false, {}, fo, e), e.c_str());
            SavedConversation rw = make_image(model, 3, 810, {}, false, {3});
            std::vector<SessionKvSource> fsrc;
            check(store_image_sources(rw, fsrc, e), e.c_str());
            AppendInput fi;
            fi.meta = &rw; fi.kv = &fsrc; fi.live_tokens = 3;
            fi.allow_branch = true; fi.fork_at = 3; fi.rewind = true; fi.exact_prefix_check = true;
            fi.include_state = true;
            AppendOptions fopt;
            const std::string want = step;
            fopt.fault = [want](const char* s) -> int { return want == s ? EIO : 0; };
            AppendResult fa;
            check(!store_append(fp, fid, fi, fopt, fa, e), (std::string("B-U18 injected ") + step).c_str());
            OpenResult after;
            check(store_open(fp, fid, false, {}, after, e), (std::string("B-U18 old head after ") + step).c_str());
            check_eq(after.committed_tokens, 6, (std::string("B-U18 head token after ") + step).c_str());
            check_eq(after.branches.size(), 1, (std::string("B-U18 no branch after ") + step).c_str());
            restore_check(fp, make_image(model, 6, 810, {}, true), "B-U18 old head restore");
            fs::remove_all(fd);
        }
        fs::remove_all(dir);
        fs::remove_all(dir2);
    }
    // B1-full-7: commit recheck discards a stale payload and re-plans once (B-U23).
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 901, {}, false, {4});
        make_store(path, base, 901);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        SavedConversation live = make_image(model, 9, 901, {}, false, {4, 6});
        std::vector<SessionKvSource> sources;
        check(store_image_sources(live, sources, e), e.c_str());
        AppendInput in;
        in.meta = &live; in.kv = &sources; in.live_tokens = 9;
        in.unchanged_tokens = 6; in.base_image_id = open.base_image_id; in.kv_chain_id = open.kv_chain_id;
        in.include_state = true;
        std::atomic<bool> moved{false};
        AppendOptions opt;
        std::string move_err;
        opt.fault = [&](const char* step) -> int {
            if (std::string(step) == "payload_done" && !moved.exchange(true)) {
                if (!store_downgrade_to_v1_for_test(path, id, move_err)) return EIO;
            }
            return 0;
        };
        AppendResult ar;
        const bool ok = store_append(path, id, in, opt, ar, e);
        check(ok, e.c_str());
        check_eq(ar.retries, 1, "B-U23 stale commit retries once");
        OpenResult after;
        check(store_open(path, id, false, {}, after, e), e.c_str());
        check_eq(after.committed_tokens, 9, "B-U23 retry publishes the new head");
        restore_check(path, make_image(model, 9, 901, {}, true), "B-U23 retry head restore");
        fs::remove_all(dir);

        // A one-branch v1 store upgraded without new tokens still writes a v2 manifest with the retired v1 branch.
        std::string dir_eq = mkdtemp_dir();
        std::string path_eq = dir_eq + "/chat.bin";
        SavedConversation eq = make_image(model, 6, 602, {}, false, {4});
        make_store(path_eq, eq, 602);
        StoreIdentity id_eq = identity_for(eq);
        OpenResult oeq;
        check(store_open(path_eq, id_eq, false, {}, oeq, e), e.c_str());
        check(store_downgrade_to_v1_for_test(path_eq, id_eq, e), e.c_str());
        check(store_open(path_eq, id_eq, false, {}, oeq, e), e.c_str());
        append_store(path_eq, eq, 6, oeq.base_image_id, oeq.kv_chain_id, false);
        OpenResult ueq;
        check(store_open(path_eq, id_eq, false, {}, ueq, e), e.c_str());
        check_eq(ueq.manifest_version, 2, "B-U25 no-token upgrade writes manifest v2");
        check_eq(ueq.branches.size(), 2, "B-U25 no-token upgrade keeps the retired branch");
        check_eq(ueq.committed_tokens, 6, "B-U25 no-token upgrade head unchanged");
        restore_check(path_eq, make_image(model, 6, 602, {}, true), "B-U25 no-token upgrade restore");
        fs::remove_all(dir_eq);
    }
    // B4: a retired v1 branch is dropped only after the v2 head covers it; its 128 B log is a root until
    // both head slots move, then GC sweeps it.  The v2 head/payload is untouched.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 6, 1401, {}, false, {4});
        make_store(path, base, 1401);
        StoreIdentity id = identity_for(base);
        std::string e;
        check(store_downgrade_to_v1_for_test(path, id, e), e.c_str());
        OpenResult v1;
        check(store_open(path, id, false, {}, v1, e), e.c_str());
        SavedConversation live = make_image(model, 8, 1401, {}, false, {4, 6});
        append_store(path, live, 6, v1.base_image_id, v1.kv_chain_id, false);
        OpenResult up;
        check(store_open(path, id, false, {}, up, e), e.c_str());
        StoreId retired{};
        for (const auto& b : up.branches) if (b.log_entry_bytes == 128) retired = b.id;
        check(!retired.zero(), "B4 retired v1 branch present");
        DropBranchResult dr;
        check(store_drop_branch(path, id, retired, {}, dr, e), e.c_str());
        OpenResult after;
        check(store_open(path, id, false, {}, after, e), e.c_str());
        check_eq(after.branches.size(), 1, "B4 retired v1 branch dropped");
        SavedConversation gone;
        check(!store_restore(path, id, 6, true, {}, gone, nullptr, nullptr, e, nullptr, retired),
              "B4 retired v1 branch no longer addressable");
        restore_check(path, make_image(model, 8, 1401, {}, true), "B4 v2 head after v1 drop");
        // One more commit moves both slots past the retired branch's old manifest; GC can unlink its log.
        SavedConversation next = make_image(model, 9, 1401, {}, false, {4, 6, 8});
        OpenResult o9;
        check(store_open(path, id, false, {}, o9, e), e.c_str());
        append_store(path, next, 8, o9.base_image_id, o9.kv_chain_id, false);
        GcResult gr;
        check(store_gc(path, id, {}, gr, e), e.c_str());
        check(gr.files_deleted > 0, "B4 retired v1 log swept after both slots");
        restore_check(path, make_image(model, 9, 1401, {}, true), "B4 v2 head after retired-log GC");
        fs::remove_all(dir);
    }

    // 1. page-major round trip over all N/M page boundaries
    {
        Model model = tiny_model();
        for (uint64_t n : {4u, 5u, 6u, 7u, 8u}) {
            for (uint64_t extra : {1u, 2u, 3u, 4u}) {
                std::string dir = mkdtemp_dir();
                std::string path = dir + "/chat.bin";
                SavedConversation base = make_image(model, n, 7, {}, false);
                make_store(path, base, 7);
                SavedConversation live = make_image(model, n + extra, 7, {}, false);
                auto opened_error = std::string{};
                OpenResult open;
                StoreIdentity id = identity_for(base);
                const bool ok_open = store_open(path, id, true, {}, open, opened_error);
                check(ok_open, opened_error.c_str());
                AppendResult ar;
                append_store(path, live, n, open.base_image_id, open.kv_chain_id, false, &ar);
                check_eq(ar.main_first_page, n / 4, "main first page");
                check_eq(ar.draft_first_page, n ? (n - 1) / 4 : 0, "draft first page");
                restore_check(path, make_image(model, n + extra, 7, {}, true), "page roundtrip");
                fs::remove_all(dir);
            }
        }
    }
    // 2. production 1-token append bound
    {
        Model model = prod_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 99, {}, false);
        make_store(path, base, 99);
        SavedConversation live = make_image(model, 5, 99, {}, false);
        OpenResult open;
        StoreIdentity id = identity_for(base);
        std::string e;
        const bool ok_open = store_open(path, id, true, {}, open, e);
        check(ok_open, e.c_str());
        AppendResult ar;
        append_store(path, live, 4, open.base_image_id, open.kv_chain_id, false, &ar);
        check_eq(ar.kv_bytes, 55808, "1-token K/V bytes");
        check_eq(ar.main_first_page, 1, "1-token main page");
        check_eq(ar.draft_first_page, 0, "1-token draft page");
        check_eq(ar.segment_count, 1, "1-token segment count");
        restore_check(path, make_image(model, 5, 99, {}, true), "1-token restore");
        fs::remove_all(dir);
    }
    // 3. 512K synthetic append: no full-prefix rewrite, page-aligned delta
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 512000, 42, {}, false);
        make_store(path, base, 42);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        Snap before = snapshot(store_directory(path), true);
        SavedConversation live = make_image(model, 512600, 42, {}, false);
        AppendResult ar;
        append_store(path, live, 512000, open.base_image_id, open.kv_chain_id, false, &ar);
        check(ar.kv_bytes < 1000000, "512k append delta bytes bounded");
        check_eq(ar.main_first_page, 512000 / 4, "512k main first page");
        check_eq(ar.draft_first_page, (512000 - 1) / 4, "512k draft first page");
        check_eq(ar.last_page, (512600 + 3) / 4, "512k last page");
        check_snapshot_unchanged(before, store_directory(path), "512k old payload");
        restore_check(path, make_image(model, 512600, 42, {}, true), "512k restore");
        fs::remove_all(dir);
    }
    // 4. unaligned state stability + wrong-chain refusal
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string a = dir + "/a.bin";
        SavedConversation base5 = make_image(model, 5, 11, {}, false);
        make_store(a, base5, 11);
        StoreIdentity id = identity_for(base5);
        OpenResult oa, ob;
        std::string e;
        check(store_open(a, id, true, {}, oa, e), e.c_str());
        SavedConversation live6 = make_image(model, 6, 11, {}, false, {5});
        AppendResult ar;
        append_store(a, live6, 5, oa.base_image_id, oa.kv_chain_id, false, &ar);
        SavedConversation unaligned_got;
        check(try_restore(a, make_image(model, 5, 11, {}, true), 5, unaligned_got, e), e.c_str());
        compare_image(unaligned_got, make_image(model, 5, 11, {}, true), "unaligned exact state restore");
        for (size_t i = 0; i < unaligned_got.kv.size(); ++i)
            if (unaligned_got.kv[i].pooled_rows > 0) expect_pooled_row(unaligned_got, 5, i, 1);
        std::string b = dir + "/b.bin";
        SavedConversation base5b = make_image(model, 5, 12, {}, false);
        make_store(b, base5b, 12);
        check(store_open(b, id, true, {}, ob, e), e.c_str());
        SavedConversation live6b = make_image(model, 6, 12, {}, false);
        std::string err;
        StoreStatus refused_status;
        check(!try_append(a, live6b, 5, ob.base_image_id, ob.kv_chain_id, false, err, &refused_status),
              "another-head base_image_id refused");
        check(err.find("prefix_unverified") != std::string::npos, "prefix_unverified error");
        check(refused_status.error == StoreError::invalid, "store status maps prefix refusal to invalid");
        err.clear();
        check(!try_append(a, live6b, 0, 0, 0, true, err, nullptr), "mutated prefix exact check refused");
        check(err.find("prefix_bytes_differ") != std::string::npos, "prefix_bytes_differ error");
        check(store_open(a, id, false, {}, oa, e), e.c_str());
        check_eq(oa.committed_tokens, 6, "head remains after refused appends");
        err.clear();
        check(try_append(a, make_image(model, 7, 11, {}, false), 0, 0, 0, true, err, nullptr),
              "exact_prefix_check is the explicit override");
        restore_check(a, make_image(model, 7, 11, {}, true), "exact-check append restore");
        fs::remove_all(dir);
    }
    // 5. checkpoint table, aligned dead row, demotion
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 8, 21, {}, false, {4});
        make_store(path, base, 21);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        const CheckpointInfo* c4 = ckpt_at(open, 4);
        const CheckpointInfo* c8 = ckpt_at(open, 8);
        check(c4 && c4->has_state, "new-base deepest non-head checkpoint keeps its state");
        check(c8 && c8->has_state, "new-base head checkpoint has state");
        SavedConversation got;
        check(try_restore(path, base, 8, got, e), e.c_str());
        compare_image(got, make_image(model, 8, 21, {}, true), "aligned dead restore");
        for (size_t i = 0; i < got.kv.size(); ++i) if (got.kv[i].pooled_rows > 0) expect_pooled_row(got, 8, i, 2);
        SavedConversation live = make_image(model, 11, 21, {}, false, {8, 9, 10});
        AppendResult append_result;
        append_store(path, live, 8, open.base_image_id, open.kv_chain_id, false, &append_result);
        uint64_t one_state = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path)))
            if (ent.path().filename().string().rfind("st-", 0) == 0) { one_state = (uint64_t) ent.file_size(); break; }
        check(one_state > 0, "state file size observed");
        check_eq(append_result.state_bytes, 2 * one_state, "append reports both newly written states");
        check(store_open(path, id, true, {}, open, e), e.c_str());
        check(ckpt_at(open, 8) && ckpt_at(open, 8)->has_state, "previous head checkpoint retained by reference");
        check(ckpt_at(open, 9) && !ckpt_at(open, 9)->has_state, "older non-head checkpoint demoted");
        check(ckpt_at(open, 10) && ckpt_at(open, 10)->has_state, "new deepest non-head checkpoint has state");
        check(try_restore(path, live, 10, got, e), e.c_str());
        compare_image(got, make_image(model, 10, 21, {}, true), "turn-boundary checkpoint exact");
        check(try_restore(path, live, 8, got, e), e.c_str());
        compare_image(got, make_image(model, 8, 21, {}, true), "previous head state retained by reference");
        fs::remove_all(dir);
    }
    // 6. v1 copy-on-adopt: original readability, copy survives deletion, all checkpoint import
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string v1 = dir + "/chat.bin";
        std::string path = v1;
        SavedConversation img = make_image(model, 1000, 31, {}, false, {500});
        SessionFileIdentity files{0x12345678, 0xABCDEF};
        size_t bytes = 0;
        std::string e;
        check(session_file_write(v1, img, files, bytes, e), e.c_str());
        struct stat before{};
        check(::lstat(v1.c_str(), &before) == 0, "v1 stat");
        const uint64_t h_before = file_hash(v1);
        SavedConversation reread;
        check(session_file_read(v1, files, reread, bytes, e), e.c_str());
        StoreIdentity id = store_identity_for(img, files);
        OpenResult open;
        check(store_open(path, id, true, OpenOptions{true, false, 3600}, open, e), e.c_str());
        check(open.legacy_base, "adopted legacy base");
        check_eq(open.committed_tokens, 1000, "v1 head tokens");
        check_eq(open.base_bytes, (uint64_t) before.st_size, "v1 base bytes accounted");
        struct stat after{};
        check(::lstat(v1.c_str(), &after) == 0, "v1 stat after");
        check(after.st_nlink == 1, "original nlink stays 1");
        check(after.st_ino == before.st_ino && after.st_size == before.st_size &&
              after.st_mtim.tv_sec == before.st_mtim.tv_sec && after.st_mtim.tv_nsec == before.st_mtim.tv_nsec,
              "original inode/size/mtime unchanged");
        check(file_hash(v1) == h_before, "original hash unchanged");
        SavedConversation after_read;
        check(session_file_read(v1, files, after_read, bytes, e), "original remains v1-readable");
        const CheckpointInfo* c500 = ckpt_at(open, 500);
        check(c500 && c500->has_state, "v1 checkpoint state imported");
        std::string base_name;
        for (const auto& ent : fs::directory_iterator(store_directory(path))) {
            std::string n = ent.path().filename().string();
            if (n.rfind("base-v1.", 0) == 0) base_name = n;
        }
        check(!base_name.empty(), "store-owned v1 copy exists");
        struct stat bst{};
        check(::lstat((store_directory(path) + "/" + base_name).c_str(), &bst) == 0 && bst.st_nlink == 1,
              "store copy nlink 1");
        check((uint64_t) bst.st_size == (uint64_t) before.st_size, "store copy size");
        check(file_hash(store_directory(path) + "/" + base_name) == h_before, "store copy hash");
        append_store(path, make_image(model, 1100, 31, {}, false, {500, 1000}), 1000, open.base_image_id,
                     open.kv_chain_id, false, nullptr);
        restore_check(path, make_image(model, 1100, 31, {}, true), "v1 adopt + append restore");
        check(file_hash(v1) == h_before, "v1 original unchanged after append");
        SavedConversation c500img;
        const bool c500ok = try_restore(path, img, 500, c500img, e);
        if (!c500ok) std::fprintf(stderr, "  v1 checkpoint restore: %s\n", e.c_str());
        check(c500ok, "v1 checkpoint restore");
        compare_image(c500img, make_image(model, 500, 31, {}, true), "v1 checkpoint restore image");
        check(::unlink(v1.c_str()) == 0, "delete original v1");
        check(store_open(path, id, true, {}, open, e), e.c_str());
        restore_check(path, make_image(model, 1100, 31, {}, true), "store survives deleting v1 original");
        fs::remove_all(dir);
    }
    // 7. dual-slot head and immutable manifests
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 41, {}, false);
        make_store(path, base, 41);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        append_store(path, make_image(model, 5, 41, {}, false), 4, open.base_image_id, open.kv_chain_id, false, nullptr);
        const std::string head = store_directory(path) + "/head";
        std::vector<uint8_t> hb;
        check(slurp(head, hb), "read head");
        check(hb.size() == 8192, "head size");
        hb[4096 + 48] ^= 0xff;
        { std::ofstream f(head, std::ios::binary | std::ios::trunc); f.write((char*) hb.data(), 8192); }
        check(store_open(path, id, false, {}, open, e), "one torn slot falls back");
        check_eq(open.committed_tokens, 4, "fallback to older head");
        hb[48] ^= 0xff;
        { std::ofstream f(head, std::ios::binary | std::ios::trunc); f.write((char*) hb.data(), 8192); }
        check(!store_open(path, id, false, {}, open, e), "both slots invalid fails closed");
        fs::remove_all(dir);
    }
    // 8. no-replace retry, torn log, root guard, exact state size
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 51, {}, false);
        make_store(path, base, 51);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        SavedConversation live = make_image(model, 5, 51, {}, false);
        fs::remove_all(dir);
        dir = mkdtemp_dir(); path = dir + "/chat.bin";
        make_store(path, base, 51);
        check(store_open(path, id, true, {}, open, e), e.c_str());
        std::string retry_err;
        {
            std::vector<SessionKvSource> sources;
            check(store_image_sources(live, sources, e), e.c_str());
            AppendInput in;
            in.meta = &live; in.kv = &sources; in.live_tokens = 5; in.unchanged_tokens = 4;
            in.base_image_id = open.base_image_id; in.kv_chain_id = open.kv_chain_id; in.include_state = true;
            AppendOptions opt;
            opt.fault = [](const char* step) { return std::strcmp(step, "head_write") == 0 ? EIO : 0; };
            AppendResult ar;
            StoreStatus st;
            const bool ok = store_append(path, id, in, opt, ar, retry_err, &st);
            check(!ok, "injected head_write fails");
            check(st.published == false, "head_write failure not published");
        }
        check(store_open(path, id, true, {}, open, e), e.c_str());
        check_eq(open.committed_tokens, 4, "old head after head_write failure");
        append_store(path, live, 4, open.base_image_id, open.kv_chain_id, false, nullptr);
        restore_check(path, make_image(model, 5, 51, {}, true), "retry after no-replace reuse");
        // torn branch log tail
        std::string logname;
        for (const auto& ent : fs::directory_iterator(store_directory(path))) {
            if (ent.path().filename().string().rfind("b-", 0) == 0) logname = ent.path().string();
        }
        check(!logname.empty(), "log exists");
        { std::ofstream f(logname, std::ios::binary | std::ios::app); const char junk[64] = {}; f.write(junk, 64); }
        check(store_open(path, id, true, {}, open, e), e.c_str());
        check_eq(open.committed_tokens, 5, "torn log tail truncated");
        restore_check(path, make_image(model, 5, 51, {}, true), "torn log restore");
        // opt-in root guard: a deployment names the protected tree at runtime
        const std::string guard_root = dir + "/protected";
        fs::create_directories(guard_root);
        setenv("STRATA_SESSION_V2_FORBIDDEN_ROOT", guard_root.c_str(), 1);
        check(!store_open(guard_root + "/x.bin", id, true, {}, open, e), "protected root refused");
        check(e.find("protected") != std::string::npos, "protected root error text");
        unsetenv("STRATA_SESSION_V2_FORBIDDEN_ROOT");
        fs::remove_all(dir);
    }
    // 9. exact production state size
    {
        Model model = prod_model();
        StateSpec big;
        big.gdn = 65863680; big.ple = 294912; big.tails = 15360; big.block_pos = 40;
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 61, big, false, {3});
        AppendResult base_result;
        make_store(path, base, 61, &base_result);
        uint64_t state_file_bytes = 0, state_total = 0;
        size_t state_files = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path))) {
            if (ent.path().filename().string().rfind("st-", 0) == 0 && ent.is_regular_file()) {
                state_file_bytes = (uint64_t) ent.file_size();
                state_total += state_file_bytes;
                ++state_files;
            }
        }
        check_eq(state_files, 2, "exact production: turn-boundary and head states");
        check_eq(state_file_bytes, 66179112ull + 4096ull, "exact S state file size");
        check_eq(base_result.state_bytes, state_total, "exact production: both state files accounted");
        restore_check(path, make_image(model, 4, 61, big, true), "66MB state restore");
        fs::remove_all(dir);
    }
    // 10. file-API fault matrix: old or new head, never a partial head
    {
        Model model = tiny_model();
        const char* steps[] = {"segment_write", "segment_fsync", "segment_publish", "state_write", "state_fsync",
                               "state_publish", "log_append", "log_fsync", "manifest_write", "manifest_fsync",
                               "manifest_publish", "manifest_published", "head_write", "head_pwrite", "head_fsync",
                               "dir_fsync", "head_dir_fsync"};
        for (const char* step : steps) {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 4, 71, {}, false);
            make_store(path, base, 71);
            StoreIdentity id = identity_for(base);
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            SavedConversation live = make_image(model, 5, 71, {}, false);
            std::vector<SessionKvSource> sources;
            check(store_image_sources(live, sources, e), e.c_str());
            AppendInput in;
            in.meta = &live; in.kv = &sources; in.live_tokens = 5; in.unchanged_tokens = 4;
            in.base_image_id = open.base_image_id; in.kv_chain_id = open.kv_chain_id; in.include_state = true;
            AppendOptions opt;
            opt.fault = [step](const char* s) { return std::strcmp(s, step) == 0 ? EIO : 0; };
            AppendResult ar;
            StoreStatus st;
            const bool appended = store_append(path, id, in, opt, ar, e, &st);
            OpenResult after;
            std::string oe;
            check(store_open(path, id, true, {}, after, oe), oe.c_str());
            check(after.committed_tokens == 4 || after.committed_tokens == 5, "fault leaves old or new head");
            SavedConversation got;
            std::string re;
            if (after.committed_tokens == 4)
                check(try_restore(path, base, 4, got, re), re.c_str());
            else
                check(try_restore(path, live, 5, got, re), re.c_str());
            if (after.committed_tokens == 4) compare_image(got, make_image(model, 4, 71, {}, true), "fault old head");
            else compare_image(got, make_image(model, 5, 71, {}, true), "fault new head");
            (void) appended;
            fs::remove_all(dir);
        }
    }
    // 11. GC roots: both head generations, no payload rewrite, orphan deletion
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 4, 81, {}, false);
        make_store(path, base, 81);
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        append_store(path, make_image(model, 5, 81, {}, false), 4, open.base_image_id, open.kv_chain_id, false, nullptr);
        check(store_open(path, id, true, {}, open, e), e.c_str());
        append_store(path, make_image(model, 6, 81, {}, false), 5, open.base_image_id, open.kv_chain_id, false, nullptr);
        const std::string sd = store_directory(path);
        std::set<std::string> manifests, payloads;
        for (const auto& ent : fs::directory_iterator(sd)) {
            std::string n = ent.path().filename().string();
            if (n.rfind("manifest.", 0) == 0) manifests.insert(n);
            if (n.rfind("s-", 0) == 0 || n.rfind("st-", 0) == 0) payloads.insert(n);
        }
        check(manifests.size() >= 3, "three manifest generations");
        check(payloads.size() >= 3, "payload files");
        const std::string orphan_seg = sd + "/s-00000000000000000000000000000001.kv";
        { std::ofstream f(orphan_seg, std::ios::binary); f << "orphan"; }
        const std::string orphan_tmp = sd + "/.tmp-orphan";
        { std::ofstream f(orphan_tmp, std::ios::binary); f << "temp"; }
        Snap before_gc = snapshot(sd, true);
        GcOptions g;
        g.temp_grace_seconds = 0;
        GcResult gr;
        check(store_gc(path, id, g, gr, e), e.c_str());
        check(!fs::exists(orphan_seg), "orphan segment swept");
        check(!fs::exists(orphan_tmp), "stale temp swept");
        for (const auto& n : payloads) {
            if (n.rfind("s-", 0) == 0) check(fs::exists(sd + "/" + n), ("segment kept " + n).c_str());
        }
        { Usage u; check(store_usage(path, id, u, e), e.c_str()); check(u.orphan_bytes == 0, "no orphan bytes after gc"); }
        check(manifests.size() >= 2, "head generations kept");
        for (const auto& n : manifests) {
            if (n == *manifests.begin()) check(!fs::exists(sd + "/" + n), "oldest manifest swept");
        }
        // current payload unchanged
        for (const auto& n : payloads) {
            if (before_gc.files.count(n) && n.rfind("s-", 0) == 0 && fs::exists(sd + "/" + n)) {
                struct stat st{};
                check(::lstat((sd + "/" + n).c_str(), &st) == 0, "kept payload stat");
                check(file_hash(sd + "/" + n) == std::get<3>(before_gc.files[n]), "kept payload hash");
            }
        }
        restore_check(path, make_image(model, 6, 81, {}, true), "restore after GC");
        fs::remove_all(dir);
    }
    // 12. P0 regression tests: v1 payload hash, first-base atomic head, orphan manifest/generation bump,
    //     torn-slot-then-append, canonical root guard, delayed retry, status mapping.
    {
        Model model = tiny_model();
        // 12a. corrupt v1 payload (last pooled byte) must fail closed before a head exists
        {
            Model one;
            one.layers = {{true, 1, 4, 4, 0}};
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation img = make_image(one, 8, 91, {}, false);
            SessionFileIdentity files{0x12345678, 0xABCDEF};
            size_t bytes = 0;
            std::string e;
            check(session_file_write(path, img, files, bytes, e), e.c_str());
            struct stat st{};
            check(::lstat(path.c_str(), &st) == 0, "v1 stat");
            const off_t bad = (off_t) st.st_size - 17;  // last payload byte, pooled part of the only layer
            const int fd = ::open(path.c_str(), O_RDWR);
            check(fd >= 0, "open v1 for corruption");
            uint8_t b = 0;
            check(::pread(fd, &b, 1, bad) == 1, "read v1 byte");
            b ^= 0x5a;
            check(::pwrite(fd, &b, 1, bad) == 1, "write v1 byte");
            ::close(fd);
            StoreIdentity id = store_identity_for(img, files);
            OpenResult open;
            check(!store_open(path, id, true, OpenOptions{true, false, 3600}, open, e), "corrupt v1 payload refused");
            check(!fs::exists(store_directory(path) + "/head"), "corrupt v1 leaves no head");
            fs::remove_all(dir);
        }
        // 12b. first base: every head-write fault leaves no all-zero durable head; the retry succeeds
        {
            const char* steps[] = {"head_write", "head_fsync", "head_publish", "head_publish_after", "dir_fsync",
                                   "head_dir_fsync"};
            for (const char* step : steps) {
                std::string dir = mkdtemp_dir();
                std::string path = dir + "/chat.bin";
                SavedConversation base = make_image(model, 4, 92, {}, false);
                std::vector<SessionKvSource> sources;
                std::string e;
                check(store_image_sources(base, sources, e), e.c_str());
                StoreIdentity id = identity_for(base);
                AppendInput in;
                in.meta = &base; in.kv = &sources; in.live_tokens = 4; in.include_state = true;
                in.exact_prefix_check = true;
                AppendOptions opt;
                opt.fault = [step](const char* s) { return std::strcmp(s, step) == 0 ? EIO : 0; };
                AppendResult ar;
                StoreStatus st;
                const bool ok = store_append(path, id, in, opt, ar, e, &st);
                OpenResult probe;
                std::string oe;
                const bool open_ok = store_open(path, id, false, {}, probe, oe);
                check(open_ok, "first-base fault never leaves an invalid durable head");
                if (!ok) check(!fs::exists(store_directory(path) + "/head") || probe.exists,
                               "first-base failure is either no head or the old valid head");
                // retry without the fault (create the base if the first attempt did not publish a head)
                AppendResult retry;
                check(store_append(path, id, in, AppendOptions{}, retry, e, &st), e.c_str());
                restore_check(path, make_image(model, 4, 92, {}, true), "first-base retry restore");
                fs::remove_all(dir);
            }
        }
        // 12c. orphan/unreferenced manifest generation after head_write and manifest_published faults; delayed retry
        for (const char* step : {"head_write", "manifest_published"}) {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 4, 93, {}, false);
            make_store(path, base, 93);
            StoreIdentity id = identity_for(base);
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            SavedConversation live = make_image(model, 5, 93, {}, false);
            std::vector<SessionKvSource> sources;
            check(store_image_sources(live, sources, e), e.c_str());
            AppendInput in;
            in.meta = &live; in.kv = &sources; in.live_tokens = 5; in.unchanged_tokens = 4;
            in.base_image_id = open.base_image_id; in.kv_chain_id = open.kv_chain_id; in.include_state = true;
            AppendOptions opt;
            opt.fault = [step](const char* s) { return std::strcmp(s, step) == 0 ? EIO : 0; };
            AppendResult ar;
            StoreStatus st;
            check(!store_append(path, id, in, opt, ar, e, &st), "injected failure before head");
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));  // last_used changes: orphan manifest differs
            check(store_open(path, id, true, {}, open, e), e.c_str());
            check_eq(open.committed_tokens, 4, "old head after injected failure");
            in.base_image_id = open.base_image_id;
            in.kv_chain_id = open.kv_chain_id;
            check(store_append(path, id, in, AppendOptions{}, ar, e, &st), e.c_str());
            restore_check(path, make_image(model, 5, 93, {}, true), "delayed retry generation bump");
            fs::remove_all(dir);
        }
        // 12d. torn active slot then append: fallback head commits a new generation instead of wedging
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 4, 94, {}, false);
            make_store(path, base, 94);
            StoreIdentity id = identity_for(base);
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            append_store(path, make_image(model, 5, 94, {}, false), 4, open.base_image_id, open.kv_chain_id, false, nullptr);
            const std::string head = store_directory(path) + "/head";
            std::vector<uint8_t> hb;
            check(slurp(head, hb), "read head");
            hb[4096 + 48] ^= 0xff;  // newer slot checksum torn
            { std::ofstream f(head, std::ios::binary | std::ios::trunc); f.write((char*) hb.data(), 8192); }
            check(store_open(path, id, true, {}, open, e), e.c_str());
            check_eq(open.committed_tokens, 4, "fallback to older valid head");
            append_store(path, make_image(model, 6, 94, {}, false), 4, open.base_image_id, open.kv_chain_id, false, nullptr);
            restore_check(path, make_image(model, 6, 94, {}, true), "append after torn-slot fallback");
            fs::remove_all(dir);
        }
        // 12e. canonical root guard: ./, //, .., and a symlink into the protected root
        {
            SavedConversation img = make_image(model, 4, 95, {}, false);
            StoreIdentity id = identity_for(img);
            OpenResult o;
            std::string e;
            std::string dir = mkdtemp_dir();
            const std::string guard_root = dir + "/protected";
            fs::create_directories(guard_root);
            setenv("STRATA_SESSION_V2_FORBIDDEN_ROOT", guard_root.c_str(), 1);
            const std::string guard_name = fs::path(guard_root).filename().string();
            check(!store_open(guard_root + "/../" + guard_name + "/x.bin", id, true, {}, o, e),
                  "dot-dot protected escape refused");
            check(!store_open(guard_root + "//x.bin", id, true, {}, o, e),
                  "double-slash protected path refused");
            std::error_code ec;
            fs::create_symlink(guard_root, dir + "/spill-link", ec);
            if (!ec) {
                check(!store_open(dir + "/spill-link/x.bin", id, true, {}, o, e), "symlink protected escape refused");
            }
            fs::create_symlink(dir + "/loop", dir + "/loop", ec);
            if (!ec) check(!store_open(dir + "/loop/x.bin", id, true, {}, o, e), "symlink loop canonicalization fails closed");
            const char* oldcwd = ::getcwd(nullptr, 0);
            std::string cwd = oldcwd ? oldcwd : "";
            std::free((void*) oldcwd);
            if (::chdir(guard_root.c_str()) == 0) {
                check(!store_open("guardtest.bin", id, true, {}, o, e), "relative protected cwd refused");
                if (::chdir(cwd.c_str()) != 0) check(false, "restore cwd");
            }
            unsetenv("STRATA_SESSION_V2_FORBIDDEN_ROOT");
            check(store_open(dir + "/./ok.bin", id, false, {}, o, e), "./ path is canonicalized, not broken");
            fs::remove_all(dir);
        }
    }
    // 13. Review P0 regressions: unaligned pooled boundary, engine proof helper, v1 equal-token,
    //     restore status, v1 copy cap, exact-path progress.
    {
        Model model = tiny_model();
        // 13a. exact-prefix check at N%4 == 3 (completing the boundary block rewrites the pooled row)
        for (uint64_t n : {5u, 6u, 7u}) {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            make_store(path, make_image(model, n, 101, {}, false), 101);
            StoreIdentity id = identity_for(make_image(model, n, 101, {}, false));
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            SavedConversation live = make_image(model, n + 1, 101, {}, false);
            AppendResult ar;
            append_store(path, live, 0, 0, 0, true, &ar);  // proof disabled: the exact page check must accept
            check(ar.prefix_bytes_checked > 0, "exact check read the prefix");
            restore_check(path, make_image(model, n + 1, 101, {}, true), "block-completion exact check");
            fs::remove_all(dir);
        }
        // 13a-real. block completion at N%4==3: the boundary pooled row changes from the partial/dead key to
        // the full-block key.  The exact-prefix check must ignore that row; the old whole-row memcmp fails here.
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 7, 1021, {}, false);
            set_pooled_row(base, 1, 0xAA, true);   // partial boundary/dead row at N=7
            make_store(path, base, 1021);
            StoreIdentity id = identity_for(base);
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            SavedConversation live = make_image(model, 8, 1021, {}, false, {7});  // retain the old head as a checkpoint
            set_pooled_row(live, 1, 0x55, false);  // completing cells 4..7 changes the full-block row
            AppendResult ar;
            append_store(path, live, 0, 0, 0, true, &ar);
            check(ar.prefix_bytes_checked > 0, "real block-completion exact check read the prefix");
            SavedConversation want_live = make_image(model, 8, 1021, {}, true);
            set_pooled_row(want_live, 1, 0x55, false);
            restore_check(path, want_live, "real block-completion restore at 8");
            SavedConversation want_base = make_image(model, 7, 1021, {}, true);
            set_pooled_row(want_base, 1, 0xAA, true);
            SavedConversation got_base;
            const bool base_ok = try_restore(path, want_base, 7, got_base, e);
            if (!base_ok) std::fprintf(stderr, "  real block-completion base restore: %s\n", e.c_str());
            check(base_ok, "real block-completion base restore at 7");
            compare_image(got_base, want_base, "real block-completion base restore at 7");
            fs::remove_all(dir);
        }
        // proof path: no prefix bytes read when base id/kv/unchanged proof is supplied
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            make_store(path, make_image(model, 7, 102, {}, false), 102);
            StoreIdentity id = identity_for(make_image(model, 7, 102, {}, false));
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            AppendResult ar;
            append_store(path, make_image(model, 8, 102, {}, false), 7, open.base_image_id, open.kv_chain_id, false, &ar);
            check_eq(ar.prefix_bytes_checked, 0, "reuse proof does not read the prefix");
            fs::remove_all(dir);
        }
        // 13b. engine proof helper semantics
        {
            OpenResult probe;
            probe.exists = true;
            probe.base_image_id = 11;
            probe.kv_chain_id = 22;
            probe.head_ids = {1000, 1001, 1002};
            probe.head_images = {{2, 0xABCD}};
            const std::vector<int32_t> good_ids = {1000, 1001, 1002, 1003};
            const std::vector<ConversationImageKey> good_imgs = {{2, 0xABCD}};
            check(store_prefix_proven(true, 11, 22, probe, good_ids, good_imgs), "proof accepts matching head");
            check(!store_prefix_proven(false, 11, 22, probe, good_ids, good_imgs), "proof requires proven flag");
            check(!store_prefix_proven(true, 12, 22, probe, good_ids, good_imgs), "proof rejects another base");
            check(!store_prefix_proven(true, 11, 23, probe, good_ids, good_imgs), "proof rejects another kv chain");
            check(!store_prefix_proven(true, 11, 22, probe, {1000, 9, 1002, 1003}, good_imgs), "proof rejects token splice");
            check(!store_prefix_proven(true, 11, 22, probe, {1000, 1001}, good_imgs), "proof rejects short prefix");
            check(!store_prefix_proven(true, 11, 22, probe, good_ids, {{2, 0xDEAD}}), "proof rejects image splice");
        }
        // 13c. v1 adoption at equal token count: ids/images and a K/V proof are mandatory
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation a = make_image(model, 7, 103, {}, false);
            SessionFileIdentity files{0x12345678, 0xABCDEF};
            size_t bytes = 0;
            std::string e;
            check(session_file_write(path, a, files, bytes, e), e.c_str());
            StoreIdentity id = store_identity_for(a, files);
            SavedConversation b = make_image(model, 7, 104, {}, false);  // same ids, different K/V
            std::string err;
            check(!try_append(path, b, 0, 0, 0, false, err, nullptr), "v1 equal-count new K/V without proof refused");
            check(err.find("prefix_unverified") != std::string::npos, "v1 equal-count prefix_unverified");
            OpenResult open;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            check_eq(open.committed_tokens, 7, "v1 equal-count head remains the adopted v1 base");
            restore_check(path, make_image(model, 7, 103, {}, true), "v1 equal-count restore remains A");
            err.clear();
            check(!try_append(path, b, 0, 0, 0, true, err, nullptr), "v1 equal-count exact K/V differ refused");
            check(err.find("prefix_bytes_differ") != std::string::npos, "v1 equal-count prefix_bytes_differ");
            SavedConversation c = make_image(model, 7, 103, {}, false);
            for (auto& t : c.live.ids) t += 5000;
            err.clear();
            check(!try_append(path, c, 0, 0, 0, false, err, nullptr), "v1 equal-count different ids refused");
            fs::remove_all(dir);
        }
        // 13d. restore status is invalid (not none/io) when the head state is missing
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 8, 105, {}, false);
            make_store(path, base, 105);
            for (const auto& ent : fs::directory_iterator(store_directory(path))) {
                if (ent.path().filename().string().rfind("st-", 0) == 0) fs::remove(ent.path());
            }
            StoreIdentity id = identity_for(base);
            SavedConversation got;
            RestorePlan plan;
            IoStats io;
            StoreStatus st;
            std::string e;
            check(!store_restore(path, id, 8, true, {}, got, &plan, &io, e, &st), "missing head state refused (exact_only)");
            check(st.error == StoreError::invalid, "restore StoreStatus.error is invalid for missing state");
            check(!st.corrupt, "missing head state is a per-target failure, not store corrupt");
            StoreStatus pst;
            e.clear();
            check(store_plan_restore(path, id, 8, {}, plan, e, &pst), "plan falls back to a cold anchor");
            check_eq(plan.restore_tokens, 0, "cold anchor is 0");
            check(plan.cold && !plan.exact_state, "plan reports cold anchor");
            fs::remove_all(dir);
        }
        // 13d-b. restore status classes: admit memory/storage and a real file-open IO failure
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 8, 112, {}, false);
            make_store(path, base, 112);
            StoreIdentity id = identity_for(base);
            auto restore_with = [&](const char* why, StoreStatus& st) {
                SessionReadLimits lim;
                lim.admit = [why](uint64_t, std::string& out) { out = why; return false; };
                SavedConversation got;
                RestorePlan plan;
                IoStats io;
                std::string e;
                return store_restore(path, id, 8, true, lim, got, &plan, &io, e, &st);
            };
            StoreStatus mem, storage;
            check(!restore_with("not enough RAM to read it", mem), "restore memory admit refused");
            check(mem.error == StoreError::memory, "restore admit maps not enough RAM to memory");
            check(!restore_with("not enough disk space for the restore", storage), "restore storage admit refused");
            check(storage.error == StoreError::storage, "restore admit maps disk space to storage");
            if (::geteuid() != 0) {
                std::string seg;
                for (const auto& ent : fs::directory_iterator(store_directory(path)))
                    if (ent.path().filename().string().rfind("s-", 0) == 0) { seg = ent.path().string(); break; }
                check(!seg.empty(), "segment exists for IO status test");
                check(::chmod(seg.c_str(), 0) == 0, "chmod segment unreadable");
                StoreStatus io_st;
                std::string e;
                SavedConversation got;
                RestorePlan plan;
                IoStats io;
                const bool ok = store_restore(path, id, 8, true, {}, got, &plan, &io, e, &io_st);
                check(!ok, "unreadable segment restore refused");
                check(io_st.error == StoreError::io, "unreadable segment maps to io");
                check(::chmod(seg.c_str(), 0600) == 0, "restore segment permissions");
            }
            fs::remove_all(dir);
        }
        // 13e. v1 copy-on-adopt cap and free-space reservation
        {
            Model one; one.layers = {{true, 1, 4, 4, 0}};
            SavedConversation img = make_image(one, 16, 106, {}, false);
            SessionFileIdentity files{0x12345678, 0xABCDEF};
            StoreIdentity id = store_identity_for(img, files);
            std::string base_dir = mkdtemp_dir();
            std::string v1 = base_dir + "/chat.bin";
            size_t bytes = 0;
            std::string e;
            check(session_file_write(v1, img, files, bytes, e), e.c_str());
            struct stat st{};
            check(::lstat(v1.c_str(), &st) == 0, "v1 cap stat");
            const uint64_t copy_bytes = (uint64_t) st.st_size;
            auto fresh = [&](const char* leaf) {
                std::string d = mkdtemp_dir();
                std::string p = d + "/" + leaf;
                std::error_code ec;
                fs::copy_file(v1, p, fs::copy_options::overwrite_existing, ec);
                check(!ec, "copy v1 fixture");
                return p;
            };
            OpenResult open;
            std::string p1 = fresh("a.bin");
            OpenOptions too_small; too_small.adopt_legacy = true; too_small.capacity_bytes = copy_bytes ? copy_bytes - 1 : 0;
            check(!store_open(p1, id, true, too_small, open, e), "v1 copy over capacity refused");
            check(!fs::exists(store_directory(p1) + "/head"), "over-cap v1 copy leaves no head");
            std::string p2 = fresh("b.bin");
            OpenOptions no_room; no_room.adopt_legacy = true; no_room.min_free_bytes = std::numeric_limits<uint64_t>::max() / 2;
            check(!store_open(p2, id, true, no_room, open, e), "v1 copy without free-space reservation refused");
            std::string p3 = fresh("c.bin");
            OpenOptions okopt; okopt.adopt_legacy = true; okopt.capacity_bytes = copy_bytes + (1u << 20);
            check(store_open(p3, id, true, okopt, open, e), e.c_str());
            check_eq(open.base_bytes, copy_bytes, "v1 base bytes counted after cap-approved adoption");
            fs::remove_all(base_dir);
            fs::remove_all(fs::path(p1).parent_path());
            fs::remove_all(fs::path(p2).parent_path());
            fs::remove_all(fs::path(p3).parent_path());
        }
        // 13e-a. v1 adoption capacity must charge both the base copy and the imported state blobs.
        {
            Model one; one.layers = {{true, 1, 4, 4, 0}};
            StateSpec big; big.gdn = 1u << 20; big.ple = 1u << 18; big.tails = 4096; big.block_pos = 64;
            SavedConversation img = make_image(one, 16, 111, big, false);
            SessionFileIdentity files{0x12345678, 0xABCDEF};
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            size_t bytes = 0;
            std::string e;
            check(session_file_write(path, img, files, bytes, e), e.c_str());
            struct stat st{};
            check(::lstat(path.c_str(), &st) == 0, "v1 state-charge stat");
            const uint64_t file_bytes = (uint64_t) st.st_size;
            StoreIdentity id = store_identity_for(img, files);
            OpenResult open;
            OpenOptions opt;
            opt.adopt_legacy = true;
            opt.capacity_bytes = file_bytes + 1024;  // base fits, imported state blob does not
            check(!store_open(path, id, true, opt, open, e), "v1 adoption over-cap by imported states refused");
            check(e.find("state") != std::string::npos || e.find("capacity") != std::string::npos,
                  "v1 state-charge refusal names the reservation");
            check(!fs::exists(store_directory(path) + "/head"), "v1 state-charge refusal leaves no head");
            fs::remove_all(dir);
        }
        // 13e-b. explicit SAVE base free-space reservation and v1 loop-key identity
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation base = make_image(model, 4, 109, {}, false);
            std::vector<SessionKvSource> sources;
            std::string e;
            check(store_image_sources(base, sources, e), e.c_str());
            StoreIdentity id = identity_for(base);
            AppendInput in;
            in.meta = &base; in.kv = &sources; in.live_tokens = 4; in.include_state = true;
            in.exact_prefix_check = true;
            AppendOptions opt;
            opt.min_free_bytes = std::numeric_limits<uint64_t>::max() / 2;
            AppendResult ar;
            StoreStatus st;
            check(!store_append(path, id, in, opt, ar, e, &st), "base free-space reservation refused");
            check(st.error == StoreError::storage, "base free-space status is storage");
            check(!fs::exists(store_directory(path) + "/head"), "refused base leaves no head");
            fs::remove_all(dir);
        }
#ifdef STRATA_WITH_LOOP
        {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            SavedConversation img = make_image(model, 8, 110, {}, false);
            img.loop_key = 77;
            SessionFileIdentity files{0x12345678, 0xABCDEF};
            size_t bytes = 0;
            std::string e;
            check(session_file_write(path, img, files, bytes, e), e.c_str());
            StoreIdentity id = store_identity_for(img, files);
            id.loop_key = 77;
            OpenResult open;
            check(store_open(path, id, true, OpenOptions{true, false, 3600, 0, 0}, open, e), e.c_str());
            SavedConversation got;
            check(try_restore(path, img, 8, got, e, nullptr), e.c_str());
            check_eq(got.loop_key, 77, "v1/v2 loop key restored");
            StoreIdentity wrong = id;
            wrong.loop_key = 0;
            check(!store_open(path, wrong, false, {}, open, e), "v1/v2 loop key mismatch refused");
            fs::remove_all(dir);
        }
#endif
        // 13f. exact path at 512K and 1M with progress callbacks (proof disabled; no reduced-RSS claim)
        for (uint64_t tokens : {512000ull, 1000000ull}) {
            std::string dir = mkdtemp_dir();
            std::string path = dir + "/chat.bin";
            make_store(path, make_image(model, tokens, 107, {}, false), 107);
            StoreIdentity id = identity_for(make_image(model, tokens, 107, {}, false));
            OpenResult open;
            std::string e;
            check(store_open(path, id, true, {}, open, e), e.c_str());
            SavedConversation live = make_image(model, tokens + 1, 107, {}, false);
            std::vector<SessionKvSource> sources;
            check(store_image_sources(live, sources, e), e.c_str());
            AppendInput in;
            in.meta = &live; in.kv = &sources; in.live_tokens = tokens + 1; in.unchanged_tokens = 0;
            in.base_image_id = 0; in.kv_chain_id = 0; in.exact_prefix_check = true; in.include_state = true;
            AppendOptions opt;
            uint64_t progress_calls = 0, progress_bytes = 0, phase_bytes = 0;
            opt.progress = [&](uint64_t d, uint64_t t) { ++progress_calls; progress_bytes = std::max(progress_bytes, d); (void) t; };
            opt.phase = [&](const char* phase, uint64_t bytes) { if (std::strcmp(phase, "exact-prefix") == 0) phase_bytes = bytes; };
            AppendResult ar;
            StoreStatus st;
            check(store_append(path, id, in, opt, ar, e, &st), e.c_str());
            check(ar.prefix_bytes_checked > 0, "large exact path checked prefix bytes");
            check(ar.prefix_bytes_checked < (64u << 20), "large synthetic exact path stays bounded");
            check(progress_calls > 0 && progress_bytes >= ar.prefix_bytes_checked, "exact path reports progress");
            check_eq(phase_bytes, ar.prefix_bytes_checked, "exact path phase bytes match");
            SessionReadLimits rlim;
            uint64_t rprogress = 0, rphase = 0;
            rlim.progress = [&](uint64_t, uint64_t) { ++rprogress; };
            rlim.phase = [&](const char* phase, uint64_t bytes) { if (std::strcmp(phase, "restore-kv") == 0) rphase = bytes; };
            SavedConversation got;
            RestorePlan rplan;
            IoStats rio;
            StoreStatus rst;
            check(store_restore(path, id, tokens + 1, true, rlim, got, &rplan, &rio, e, &rst), e.c_str());
            compare_image(got, make_image(model, tokens + 1, 107, {}, true), "large exact-path restore");
            check(rprogress > 0, "restore reports page progress");
            check_eq(rphase, rplan.payload_bytes, "restore phase bytes match plan payload");
            fs::remove_all(dir);
        }
    }
    // 13g. A checkpoint inside a segment, at 100K scale.  The engine keeps its last-turn checkpoint at the last
    // <|im_start|> (generate.cpp cuts/checkpoint_at), which is not a segment end.  Building that checkpoint's chain
    // value used to scan every page version for every page: O(pages * layer/parts * versions), ~87 s at 99,591 tokens,
    // which the engine watchdog (70 s) stopped in the E2E SAVE.  A checkpoint exactly at a segment end did 117 ms.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        const uint64_t tokens = 99591, inside = 99567;   // inside: T%4==3, and not an entry end (entry ends: multiples of 4096, then 99591)
        SavedConversation base = make_image(model, tokens, 4242, {}, false, {inside});
        const auto t0 = std::chrono::steady_clock::now();
        make_store(path, base, 4242);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "  100k in-segment checkpoint capture: %.1f ms\n", ms);
        check(ms < 10000.0, "in-segment checkpoint at 100k stays well under the watchdog");
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, false, {}, open, e), e.c_str());
        check_eq(open.committed_tokens, tokens, "100k in-segment checkpoint base head");
        const CheckpointInfo* c = ckpt_at(open, inside);
        check(c && c->has_state, "in-segment turn-boundary checkpoint keeps its state");
        check(c && c->kv_chain_id != 0, "in-segment checkpoint chain value computed");
        fs::remove_all(dir);
    }
    // 13h. The indexed chain lookup must compute the same value as a segment entry does: a page-aligned checkpoint at
    // 99,568 is inside the final segment with the default 1024-page chunks, and is exactly an entry end when the
    // chunks are 889 pages (24,892 pages = 28 * 889).  Both stores must report the same kv_chain_id.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        const uint64_t tokens = 99591, aligned = 99568;
        SavedConversation base = make_image(model, tokens, 4243, {}, false, {aligned});
        std::string a = dir + "/a.bin", b = dir + "/b.bin";
        make_store(a, base, 4243);
        make_store(b, base, 4243, nullptr, 889);
        StoreIdentity id = identity_for(base);
        OpenResult oa, ob;
        std::string e;
        check(store_open(a, id, false, {}, oa, e), e.c_str());
        check(store_open(b, id, false, {}, ob, e), e.c_str());
        const CheckpointInfo* ca = ckpt_at(oa, aligned);
        const CheckpointInfo* cb = ckpt_at(ob, aligned);
        check(ca && cb, "aligned checkpoint present in both stores");
        check(ca && cb && ca->kv_chain_id == cb->kv_chain_id,
              "indexed chain value equals the segment-entry chain value");
        check(ca && cb && ca->token_chain_hash == cb->token_chain_hash, "checkpoint token chain is segmentation independent");
        check(ca && ca->kv_chain_id != 0, "aligned checkpoint chain value computed");
        fs::remove_all(dir);
    }
    // 14. S2 restore->next-prompt reuse: the exact restored head is an addressable checkpoint, and a following
    //     proof-based append reuses it without reading the prefix.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 100, 120, {}, false);
        AppendResult base_result;
        make_store(path, base, 120, &base_result);
        check(base_result.state_bytes > 0, "create_base reports the exact head state bytes");
        uint64_t state_file_bytes = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path)))
            if (ent.path().filename().string().rfind("st-", 0) == 0) state_file_bytes = (uint64_t) ent.file_size();
        check_eq(base_result.state_bytes, state_file_bytes, "create_base state_bytes matches the state file");
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        SavedConversation got;
        RestorePlan plan;
        IoStats io;
        StoreStatus st;
        check(store_restore(path, id, 100, true, {}, got, &plan, &io, e, &st), e.c_str());
        check_eq(got.checkpoints.size(), 1, "restored exact head exposed as one checkpoint");
        check(got.checkpoints[0].ids == got.live.ids, "restored head checkpoint ids are the live ids");
        check(got.checkpoints[0].gdn == got.live.gdn && got.checkpoints[0].ple == got.live.ple &&
              got.checkpoints[0].dead == got.live.dead && got.checkpoints[0].block_pos == got.live.block_pos,
              "restored head checkpoint state is the exact live state");
        bool plan_head = false;
        for (const auto& c : plan.checkpoints)
            if (c.tokens == 100 && c.has_state) plan_head = true;
        check(plan_head, "restore plan advertises the exact head checkpoint");
        SavedConversation next = make_image(model, 101, 120, {}, false);
        next.checkpoints = got.checkpoints;   // first post-restore turn's checkpoint table
        std::vector<SessionKvSource> sources;
        check(store_image_sources(next, sources, e), e.c_str());
        AppendInput in;
        in.meta = &next; in.kv = &sources; in.live_tokens = 101;
        in.unchanged_tokens = 100; in.base_image_id = open.base_image_id; in.kv_chain_id = open.kv_chain_id;
        in.exact_prefix_check = false; in.include_state = true;
        AppendOptions opt;
        AppendResult ar;
        check(store_append(path, id, in, opt, ar, e, &st), e.c_str());
        check_eq(ar.prefix_bytes_checked, 0, "post-restore reuse proof reads no prefix");
        restore_check(path, make_image(model, 101, 120, {}, true), "post-restore reuse restore");
        fs::remove_all(dir);
    }
    // 15. Turn-boundary retention for a content-only OpenAI-style next prompt.  The exact head cannot serve a prompt
    //     that omits the saved reasoning, but the deepest non-head checkpoint (the engine's turn boundary) can.  S1
    //     keeps exactly two states: that boundary and the exact head; older checkpoints stay demoted.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/chat.bin";
        SavedConversation base = make_image(model, 100, 130, {}, false, {40, 96});
        AppendResult base_result;
        make_store(path, base, 130, &base_result);
        uint64_t state_total = 0;
        size_t state_files = 0;
        for (const auto& ent : fs::directory_iterator(store_directory(path))) {
            if (ent.path().filename().string().rfind("st-", 0) != 0) continue;
            state_total += (uint64_t) ent.file_size();
            ++state_files;
        }
        check_eq(state_files, 2, "turn-boundary and head states written");
        check_eq(base_result.state_bytes, state_total, "create_base state_bytes counts both states");
        StoreIdentity id = identity_for(base);
        OpenResult open;
        std::string e;
        check(store_open(path, id, true, {}, open, e), e.c_str());
        const CheckpointInfo* boundary = ckpt_at(open, 96);
        const CheckpointInfo* older = ckpt_at(open, 40);
        const CheckpointInfo* head = ckpt_at(open, 100);
        check(boundary && boundary->has_state, "deepest non-head checkpoint keeps state");
        check(older && !older->has_state, "older checkpoint demoted");
        check(head && head->has_state, "head keeps its exact state");
        SavedConversation got;
        RestorePlan plan;
        IoStats io;
        StoreStatus st;
        check(store_restore(path, id, 100, true, {}, got, &plan, &io, e, &st), e.c_str());
        check_eq(got.checkpoints.size(), 1, "exact-head restore exposes the head checkpoint");
        bool plan_boundary = false, plan_head = false;
        for (const auto& c : plan.checkpoints) {
            if (c.tokens == 96 && c.has_state) plan_boundary = true;
            if (c.tokens == 100 && c.has_state) plan_head = true;
        }
        check(plan_boundary && plan_head, "restore plan advertises both state-backed checkpoints");
        // generate.cpp materializes every other advertised checkpoint with its own store_restore and hands the
        // resulting live state to the engine; emulate that here to get the two-checkpoint table the next prompt sees.
        SavedConversation at_boundary;
        check(store_restore(path, id, 96, true, {}, at_boundary, nullptr, &io, e, &st), e.c_str());
        check(at_boundary.live.gdn == state_for(model, {}, 96, 130).gdn,
              "turn-boundary restore returns the retained state");
        std::vector<ConversationCheckpoint> restored_checkpoints{at_boundary.live, got.live};
        const ConversationCheckpoint* restored_boundary = &restored_checkpoints[0];
        check(restored_boundary->ids.size() == 96, "restored boundary checkpoint present");
        check(restored_boundary->gdn == state_for(model, {}, 96, 130).gdn &&
              restored_boundary->dead == state_for(model, {}, 96, 130).dead,
              "restored boundary state is the exact turn-boundary state");
        // A content-only next prompt shares the saved history through the turn boundary and diverges before the head.
        SavedConversation next = make_image(model, 101, 131, {}, false);
        for (size_t i = 96; i < next.live.ids.size(); ++i) next.live.ids[i] = (int32_t) (9000 + i);
        uint64_t reused = 0;
        for (const auto& c : restored_checkpoints)
            if (c.ids.size() <= next.live.ids.size() && c.ids.size() > reused &&
                std::equal(c.ids.begin(), c.ids.end(), next.live.ids.begin()))
                reused = c.ids.size();
        check_eq(reused, 96, "content-only next prompt matches only the turn boundary");
        check(reused + 64 >= 100, "turn-boundary reuse is within 64 tokens of the saved head");
        fs::remove_all(dir);
    }
    // C3: a streamed restore through RestoreSink is byte-identical to the full plan image, allocates no K/V image,
    // and reports plan_stale/checksum failures without touching the store.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/stream.bin";
        SavedConversation base = make_image(model, 9, 301, {}, true);
        make_store(path, base, 301);
        StoreIdentity id = identity_for(base);
        RestorePlan plan;
        std::string e;
        StoreStatus st;
        check(store_plan_restore(path, id, 9, {}, plan, e, &st), e.c_str());
        check_eq(plan.restore_tokens, 9, "C3 plan: exact target");
        SavedConversation full;
        check(store_restore_plan(plan, {}, full, nullptr, e, &st), e.c_str());
        const uint64_t page = 4;
        const uint64_t pages = (plan.restore_tokens + page - 1) / page;
        std::vector<std::array<std::vector<uint8_t>, 5>> pools(plan.layers.size());
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            const auto& l = plan.layers[i];
            for (int p = 0; p < 4; ++p)
                pools[i][(size_t) p].assign((size_t) (pages * l.page_bytes[p]), 0xEE);
            if (l.indexed)
                pools[i][4].assign((size_t) ((plan.restore_tokens / page + 1) * l.row_bytes), 0xEE);
        }
        size_t max_write = 0;
        RestoreSink sink;
        sink.write = [&](uint32_t layer, uint32_t part, uint64_t offset, const uint8_t* data, size_t n) {
            if (layer >= pools.size() || part >= 5) return false;
            auto& b = pools[layer][part];
            if (offset > b.size() || n > b.size() - offset) return false;
            std::memcpy(b.data() + offset, data, n);
            max_write = std::max(max_write, n);
            return true;
        };
        sink.zero = [&](uint32_t layer, uint32_t part, uint64_t offset, size_t n) {
            if (layer >= pools.size() || part >= 5) return false;
            auto& b = pools[layer][part];
            if (offset > b.size() || n > b.size() - offset) return false;
            std::memset(b.data() + offset, 0, n);
            return true;
        };
        SavedConversation meta;
        meta.checkpoints.push_back(state_for(model, {}, 4, 301));   // a lower checkpoint the caller already decoded
        meta.store.store_id = plan.store_id;
        meta.store.base_image_id = plan.base_image_id;
        meta.store.head_tokens = plan.restore_tokens;
        meta.store.head_kv_chain_id = plan.kv_chain_id;
        meta.store.first_dirty = plan.restore_tokens;
        meta.store.chain = plan.chain;
        check(store_restore_plan_streamed(plan, {}, sink, meta, nullptr, e, &st), e.c_str());
        check_eq(meta.checkpoints.size(), 2, "C3 stream: lower checkpoints survive and the exact head is added");
        check_eq(meta.checkpoints.front().ids.size(), 4, "C3 stream: the lower checkpoint is unchanged");
        check(meta.store.store_id == plan.store_id && meta.store.head_tokens == plan.restore_tokens &&
              meta.store.head_kv_chain_id == plan.kv_chain_id,
              "C3 stream: plan_meta keeps the store/head/kv chain");
        check(meta.kv.empty(), "C3 stream: no K/V image is built");
        check(meta.live.ids == full.live.ids && meta.live.imgs == full.live.imgs, "C3 stream: live ids/images");
        check(meta.live.gdn == full.live.gdn && meta.live.ple == full.live.ple &&
              meta.live.tails == full.live.tails && meta.live.dead == full.live.dead &&
              meta.live.block_pos == full.live.block_pos, "C3 stream: running state");
        check(max_write <= (4u << 20), "C3 stream: reads stay within the 4 MiB run");
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            const auto& l = plan.layers[i];
            const auto& got = full.kv[i];
            const std::array<const ConversationBuffer*, 4> want = {&got.k, &got.v, &got.k_scale, &got.v_scale};
            for (int p = 0; p < 4; ++p) {
                const size_t n = (size_t) (pages * l.page_bytes[p]);
                const std::vector<uint8_t> expect = [&] {
                    std::vector<uint8_t> v(n);
                    if (n) want[(size_t) p]->visit(0, n, [&](const uint8_t* q, size_t c, size_t at) {
                        std::memcpy(v.data() + at, q, c); return true;
                    });
                    return v;
                }();
                check(std::equal(expect.begin(), expect.end(), pools[i][(size_t) p].begin()),
                      "C3 stream: K/V part bytes match the full image");
            }
            if (l.indexed) {
                const size_t n = (size_t) ((plan.restore_tokens / page) * l.row_bytes);
                std::vector<uint8_t> expect(n);
                if (n) full.kv[i].pooled.visit(0, n, [&](const uint8_t* q, size_t c, size_t at) {
                    std::memcpy(expect.data() + at, q, c); return true;
                });
                check(std::equal(expect.begin(), expect.end(), pools[i][4].begin()),
                      "C3 stream: index rows match the full image");
            }
        }
        OpenResult open_ok;
        check(store_open(path, id, false, {}, open_ok, e), e.c_str());
        check_eq(open_ok.committed_tokens, 9, "C3 stream: store head unchanged after a successful stream");
        // plan_stale: a plan with a closed page fd must not read or write.
        RestorePlan stale = plan;
        for (auto& fd : stale.fds) fd.fd.reset();
        SavedConversation none;
        check(!store_restore_plan_streamed(stale, {}, sink, none, nullptr, e, &st), "C3 stream: closed fds refused");
        check(st.plan_stale, "C3 stream: closed fds set plan_stale");
        // A payload checksum failure is reported corrupt; the store keeps its head (read-only path).
        check(!plan.pages.empty(), "C3 stream: plan has pages");
        const auto& first_page = plan.pages.front();
        check(first_page.fd_index < plan.fds.size(), "C3 stream: page fd is planned");
        const fs::path seg = fs::path(store_directory(path)) / plan.fds[first_page.fd_index].name;
        check(fs::exists(seg), "C3 stream: the page's segment exists");
        {
            // Flip one byte inside the first planned page's payload.  The plan needs no K/V read for it (only the
            // boundary page), so the streamed read itself must catch the checksum.
            std::fstream f(seg, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0;
            f.seekg((std::streamoff) first_page.file_offset);
            f.read(&c, 1);
            f.clear();
            f.seekp((std::streamoff) first_page.file_offset);
            c ^= 0x5a;
            f.write(&c, 1);
            f.flush();
        }
        RestorePlan after = plan;   // same planned fds; the segment bytes behind them changed
        st = {};
        const Snap before_fail = snapshot(store_directory(path), true);
        SavedConversation bad;
        check(!store_restore_plan_streamed(after, {}, sink, bad, nullptr, e, &st), "C3 stream: checksum failure refused");
        check(st.corrupt, "C3 stream: checksum failure sets corrupt");
        check_snapshot_unchanged(before_fail, store_directory(path), "C3 stream: a failed restore leaves the store unchanged");
        // The state-only half reads no pages and still yields the exact running state.
        SavedConversation state_only;
        check(store_restore_state(after, {}, state_only, nullptr, e, &st), e.c_str());
        check(state_only.kv.empty(), "C3 state-only: no K/V image");
        check(state_only.live.ids == full.live.ids && state_only.live.gdn == full.live.gdn,
              "C3 state-only: running state matches");
        fs::remove_all(dir);
    }
    // C3: a non-head streamed restore still publishes the live state as a checkpoint (as take_serial does), and a
    // bad_alloc during the stream is contained, reported as memory, and leaves the store untouched.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/lower.bin";
        SavedConversation img = make_image(model, 9, 302, {}, true, {4});
        make_store(path, img, 302);
        StoreIdentity id = identity_for(img);
        RestorePlan lower;
        std::string e;
        StoreStatus st;
        check(store_plan_restore(path, id, 4, {}, lower, e, &st), e.c_str());
        check_eq(lower.restore_tokens, 4, "C3 non-head: exact lower target");
        check_eq(lower.head_tokens, 9, "C3 non-head: branch head is longer than the target");
        RestoreSink sink;
        sink.write = [](uint32_t, uint32_t, uint64_t, const uint8_t*, size_t) { return true; };
        sink.zero = [](uint32_t, uint32_t, uint64_t, size_t) { return true; };
        SavedConversation meta;
        check(store_restore_plan_streamed(lower, {}, sink, meta, nullptr, e, &st), e.c_str());
        check_eq(meta.checkpoints.size(), 1, "C3 non-head: the live state is published as a checkpoint");
        check_eq(meta.checkpoints.front().ids.size(), 4, "C3 non-head: the checkpoint is at the restored prefix");
        SavedConversation expect;
        check(store_restore(path, id, 4, true, {}, expect, nullptr, nullptr, e, &st), e.c_str());
        check(meta.live.gdn == expect.live.gdn && meta.live.dead == expect.live.dead,
              "C3 non-head: the live state matches the full restore");
        RestorePlan full;
        check(store_plan_restore(path, id, 9, {}, full, e, &st), e.c_str());
        const Snap before_fail = snapshot(store_directory(path), true);
        RestoreSink boom;
        bool threw = false;
        boom.write = [](uint32_t, uint32_t, uint64_t, const uint8_t*, size_t) -> bool {
            throw std::bad_alloc();
        };
        boom.zero = [](uint32_t, uint32_t, uint64_t, size_t) { return true; };
        SavedConversation bad;
        bool ok = true;
        st = {};
        try {
            ok = store_restore_plan_streamed(full, {}, boom, bad, nullptr, e, &st);
        } catch (...) {
            threw = true;
        }
        check(!threw && !ok, "C3 bad_alloc: the stream fails instead of escaping");
        check(st.error == StoreError::memory, "C3 bad_alloc: status is memory");
        check_snapshot_unchanged(before_fail, store_directory(path), "C3 bad_alloc: store unchanged");
        fs::remove_all(dir);
    }
    // C3: the 12-layer (11 K/V layers at this model) plan maps every indexed layer's part-4 rows and the draft
    // layer without one; the state's dead array carries one row per indexed layer.  This is the CPU-visible half of
    // the kv_mode=1 idx/dead mapping (the pool pointer half needs a GPU build).
    {
        Model model = prod_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/prod.bin";
        SavedConversation img = make_image(model, 12, 777, {}, true);
        make_store(path, img, 777);
        StoreIdentity id = identity_for(img);
        RestorePlan plan;
        std::string e;
        StoreStatus st;
        check(store_plan_restore(path, id, 12, {}, plan, e, &st), e.c_str());
        check_eq(plan.layers.size(), model.layers.size(), "C3 12-layer: one planned layer per K/V layer");
        uint64_t indexed = 0;
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            check_eq(plan.layers[i].indexed ? 1 : 0, model.layers[i].indexed ? 1 : 0, "C3 12-layer: indexed flag");
            if (plan.layers[i].indexed) ++indexed;
        }
        check_eq(indexed, 10, "C3 12-layer: ten indexed layers");
        const uint64_t page = 4;
        const uint64_t pages = (plan.restore_tokens + page - 1) / page;
        std::array<std::vector<uint8_t>, 11> pooled;
        std::array<int, 11> pooled_writes{};
        std::array<size_t, 5> part_writes{}, part_bytes{};
        RestoreSink sink;
        sink.write = [&](uint32_t layer, uint32_t part, uint64_t offset, const uint8_t* data, size_t n) {
            if (layer >= plan.layers.size() || part >= 5) return false;
            if (part == 4) {
                const auto& l = plan.layers[layer];
                if (!l.indexed || offset > (uint64_t) img.kv[layer].pooled.size() ||
                    n > (uint64_t) img.kv[layer].pooled.size() - offset) return false;
                pooled[layer].resize((size_t) img.kv[layer].pooled.size());
                std::memcpy(pooled[layer].data() + offset, data, n);
                ++pooled_writes[layer];
            }
            ++part_writes[part];
            part_bytes[part] += n;
            return true;
        };
        sink.zero = [&](uint32_t layer, uint32_t part, uint64_t offset, size_t n) {
            (void) layer; (void) part; (void) offset; (void) n;
            return true;
        };
        SavedConversation meta;
        check(store_restore_plan_streamed(plan, {}, sink, meta, nullptr, e, &st), e.c_str());
        check_eq(meta.live.dead.size(), (size_t) (indexed * (uint64_t) model.layers[0].idx_dim * sizeof(float)),
                 "C3 12-layer: dead array is one row per indexed layer");
        check(pooled_writes[10] == 0, "C3 12-layer: the draft layer writes no pooled rows");
        for (size_t i = 0; i < 10; ++i)
            check(pooled_writes[i] > 0, "C3 12-layer: every indexed layer writes pooled rows");
        check(part_writes[4] >= 10, "C3 12-layer: every indexed layer writes a pooled run");
        check_eq(part_bytes[4], (uint64_t) pages * 10 * plan.layers[0].row_bytes,
                 "C3 12-layer: one pooled row per page per indexed layer");
        for (size_t i = 0; i < 10; ++i) {
            const size_t n = (size_t) ((plan.restore_tokens / page) * plan.layers[i].row_bytes);
            std::vector<uint8_t> expect(n);
            if (n) img.kv[i].pooled.visit(0, n, [&](const uint8_t* q, size_t c, size_t at) {
                std::memcpy(expect.data() + at, q, c); return true;
            });
            check(std::equal(expect.begin(), expect.end(), pooled[i].begin()),
                  "C3 12-layer: pooled rows stay in their layer's pool");
        }
        fs::remove_all(dir);
    }
    // Watchdog patch A: the store write path beats progress while it streams pages/state (no allow, no timeout
    // widening).  A 1M park must never look like a hang to the 60 s watchdog.
    {
        Model model = tiny_model();
        std::string dir = mkdtemp_dir();
        std::string path = dir + "/beats.bin";
        SavedConversation img = make_image(model, 9, 401, {}, true);
        const uint64_t before = progress().beats.load(std::memory_order_relaxed);
        make_store(path, img, 401);
        const uint64_t after = progress().beats.load(std::memory_order_relaxed);
        check(after > before, "progress: store write beats the watchdog");
        RestorePlan plan;
        std::string e;
        StoreStatus st;
        check(store_plan_restore(path, identity_for(img), 9, {}, plan, e, &st), e.c_str());
        const uint64_t r0 = progress().beats.load(std::memory_order_relaxed);
        SavedConversation full;
        check(store_restore_plan(plan, {}, full, nullptr, e, &st), e.c_str());
        check(progress().beats.load(std::memory_order_relaxed) > r0, "progress: full restore page loop beats");
        RestoreSink sink;
        sink.write = [](uint32_t, uint32_t, uint64_t, const uint8_t*, size_t) { return true; };
        sink.zero = [](uint32_t, uint32_t, uint64_t, size_t) { return true; };
        SavedConversation meta;
        const uint64_t s0 = progress().beats.load(std::memory_order_relaxed);
        check(store_restore_plan_streamed(plan, {}, sink, meta, nullptr, e, &st), e.c_str());
        check(progress().beats.load(std::memory_order_relaxed) > s0, "progress: streamed restore page loop beats");
        fs::remove_all(dir);
    }
    std::fprintf(stderr, "Gate A + B1 full tests: %d checks\n", checks);
    std::fprintf(stderr, "PASS\n");
    return 0;
}
