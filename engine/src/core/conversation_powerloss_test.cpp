// B4 real power-loss helper: create a v2 store with base/append/branch/rewind, marking every commit step in
// dm-log-writes, then verify whatever old/new head is mounted after a replay.  CPU-only, no model.
#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

using namespace strata::core;
using namespace strata::core::delta;
namespace fs = std::filesystem;

namespace {

struct LayerSpec { bool indexed = true; int64_t heads = 1, head_dim = 4, idx_dim = 4; };
struct Model { std::vector<LayerSpec> layers; };
Model model() { return {{{true, 1, 4, 4}, {true, 1, 4, 4}, {false, 1, 4, 4}}}; }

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
void fillv(ConversationBuffer& b, size_t n, const std::function<uint8_t(size_t)>& fn) {
    b.resize(n);
    if (!n) return;
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = fn(at + i);
        return true;
    });
}
void fill(std::vector<uint8_t>& v, size_t n, const std::function<uint8_t(size_t)>& fn) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = fn(i);
}
uint64_t bpc(const LayerSpec& l, int p) {
    return (p == 0 || p == 1) ? (uint64_t) l.heads * (uint64_t) l.head_dim : 0;
}
ConversationCheckpoint state_for(const Model& m, uint64_t tokens, uint64_t seed) {
    ConversationCheckpoint c;
    for (uint64_t i = 0; i < tokens; ++i) c.ids.push_back((int32_t) (1000 + i));
    if (tokens > 2) c.imgs.push_back({2, 0x1234});
    fill(c.gdn, 64, [&](size_t i) { return det(seed, 0, 4, 0, 0, 0, (int) i); });
    fill(c.ple, 16, [&](size_t i) { return det(seed, 1, 4, 0, 0, 0, (int) i); });
    fill(c.tails, 32, [&](size_t i) { return det(seed, 2, 4, 0, 0, 0, (int) i); });
    fill(c.block_pos, 8, [&](size_t i) { return det(seed, 3, 4, 0, 0, 0, (int) i); });
    for (const auto& l : m.layers) if (l.indexed) c.dead.resize(c.dead.size() + 16);
    for (size_t i = 0; i < c.dead.size(); ++i) c.dead[i] = det(seed, 4, 4, tokens / 4, 0, 0, (int) i);
    c.used = 17;
    return c;
}
SavedConversation make_image(const Model& m, uint64_t tokens, uint64_t seed,
                             const std::vector<uint64_t>& checkpoints = {}) {
    SavedConversation img;
    for (size_t i = 0; i < img.geometry.size(); ++i) img.geometry[i] = 10 + (int64_t) i;
    img.layer_lo = 0;
    img.layer_hi = (int64_t) m.layers.size();
    img.cvec = true;
    img.live = state_for(m, tokens, seed);
    for (uint64_t t : checkpoints) img.checkpoints.push_back(state_for(m, t, seed));
    img.kv.resize(m.layers.size());
    const uint64_t cells = ((tokens + 3) / 4) * 4;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const auto& l = m.layers[li];
        auto& kv = img.kv[li];
        kv.format = 1; kv.cells = (int64_t) cells;
        kv.heads = l.heads; kv.head_dim = l.head_dim; kv.page_size = 4;
        kv.pooled_rows = l.indexed ? (int64_t) (tokens / 4 + 1) : 0;
        kv.idx_dim = l.idx_dim;
        for (int p = 0; p < 4; ++p) {
            const uint64_t per = bpc(l, p);
            const uint64_t page_bytes = per * 4;
            ConversationBuffer* b = p == 0 ? &kv.k : p == 1 ? &kv.v : p == 2 ? &kv.k_scale : &kv.v_scale;
            fillv(*b, (size_t) (cells * per), [&](size_t off) {
                const uint64_t pg = page_bytes ? off / page_bytes : 0;
                const uint64_t in_page = page_bytes ? off % page_bytes : 0;
                const uint64_t per_head_cell = l.heads ? per / (uint64_t) l.heads : 0;
                const int head = per_head_cell ? (int) (in_page / (per_head_cell * 4)) : 0;
                const uint64_t cell = per_head_cell ? (in_page % (per_head_cell * 4)) / per_head_cell : 0;
                const int byte = per_head_cell ? (int) (in_page % per_head_cell) : 0;
                return det(seed, (int) li, p, pg, head, (int) cell, byte);
            });
        }
        if (l.indexed) {
            const uint64_t rb = (uint64_t) l.idx_dim * 4;
            fillv(kv.pooled, (size_t) ((tokens / 4 + 1) * rb),
                  [&](size_t off) { return det(seed, (int) li, 4, off / rb, 0, 0, (int) (off % rb)); });
        }
    }
    return img;
}
StoreIdentity identity_for(const SavedConversation& img) {
    SessionFileIdentity f{0x12345678, 0xABCDEF};
    return store_identity_for(img, f);
}

std::string g_dm, g_marks;
unsigned g_mark_seq = 0;
void mark(const std::string& name) {
    if (g_dm.empty()) return;
    const std::string cmd = "dmsetup message " + g_dm + " 0 mark " + name;
    if (std::system(cmd.c_str()) != 0)
        std::fprintf(stderr, "powerloss: mark failed: %s\n", cmd.c_str());
    if (!g_marks.empty()) {
        std::ofstream f(g_marks, std::ios::app);
        f << name << "\n";
        f.flush();
    }
}
int fault_mark(const char* step) {
    mark("f" + std::to_string(++g_mark_seq) + "-" + step);
    return 0;
}

bool append_store(const std::string& path, const SavedConversation& img, AppendInput in, AppendOptions opt,
                  AppendResult& ar, std::string& e) {
    std::vector<SessionKvSource> sources;
    if (!store_image_sources(img, sources, e)) return false;
    in.meta = &img;
    in.kv = &sources;
    in.live_tokens = img.live.ids.size();
    in.include_state = true;
    in.state_policy = StatePolicy::exact;
    opt.exact = true;
    opt.fault = fault_mark;
    return store_append(path, identity_for(img), in, opt, ar, e);
}

int create_store(const std::string& dir) {
    const Model m = model();
    const std::string path = dir + "/store";
    std::string e;
    SavedConversation base = make_image(m, 8, 77, {4, 6});
    AppendInput bi;
    AppendResult ar;
    mark("base_begin");
    if (!append_store(path, base, bi, {}, ar, e)) { std::fprintf(stderr, "base: %s\n", e.c_str()); return 1; }
    mark("base_done");

    SavedConversation app = make_image(m, 10, 77, {4, 6, 8});
    AppendInput ai;
    ai.exact_prefix_check = true;
    mark("append_begin");
    if (!append_store(path, app, ai, {}, ar, e)) { std::fprintf(stderr, "append: %s\n", e.c_str()); return 1; }
    mark("append_done");

    SavedConversation br = make_image(m, 12, 77, {6});
    for (size_t i = 6; i < br.live.ids.size(); ++i) br.live.ids[i] += 5000;
    AppendInput bri;
    bri.allow_branch = true;
    bri.fork_at = 6;
    bri.exact_prefix_check = true;
    mark("branch_begin");
    if (!append_store(path, br, bri, {}, ar, e)) { std::fprintf(stderr, "branch: %s\n", e.c_str()); return 1; }
    mark("branch_done");

    SavedConversation rw = make_image(m, 7, 77, {7});
    for (size_t i = 6; i < rw.live.ids.size(); ++i) rw.live.ids[i] += 5000;
    for (auto& c : rw.checkpoints) for (auto& t : c.ids) if (t >= 1006) t += 5000;
    AppendInput ri;
    ri.allow_branch = true;
    ri.fork_at = 7;
    ri.rewind = true;
    ri.exact_prefix_check = true;
    mark("rewind_begin");
    if (!append_store(path, rw, ri, {}, ar, e)) { std::fprintf(stderr, "rewind: %s\n", e.c_str()); return 1; }
    mark("rewind_done");
    std::printf("CREATED %s\n", path.c_str());
    return 0;
}

int verify_store(const std::string& dir, bool allow_empty) {
    const Model m = model();
    const std::string path = dir + "/store";
    const std::string sdir = store_directory(path);
    if (!fs::exists(sdir) || !fs::exists(sdir + "/head")) {
        if (allow_empty) { std::printf("EMPTY\n"); return 0; }
        std::fprintf(stderr, "missing store/head\n");
        return 2;
    }
    StoreProbe probe;
    std::string e;
    if (!store_probe(path, probe, e) || !probe.exists || probe.corrupt) {
        std::fprintf(stderr, "corrupt: %s\n", e.c_str());
        return 3;
    }
    StoreIdentity id = identity_for(make_image(m, 8, 77, {4, 6}));
    OpenResult open;
    StoreStatus st;
    if (!store_open(path, id, false, {}, open, e, &st)) {
        std::fprintf(stderr, "open: %s\n", e.c_str());
        return 4;
    }
    for (const auto& b : open.branches) {
        SavedConversation out;
        RestorePlan plan;
        if (!store_restore(path, id, b.head_tokens, true, {}, out, &plan, nullptr, e, &st, b.id)) {
            std::fprintf(stderr, "branch %llx/%llx head %llu: %s\n",
                         (unsigned long long) b.id.lo, (unsigned long long) b.id.hi,
                         (unsigned long long) b.head_tokens, e.c_str());
            return 5;
        }
        if (out.live.ids.size() != b.head_tokens) {
            std::fprintf(stderr, "branch head %llu restored %zu tokens\n",
                         (unsigned long long) b.head_tokens, out.live.ids.size());
            return 6;
        }
    }
    std::printf("VALID head=%llu branches=%zu version=%u\n",
                (unsigned long long) open.committed_tokens, open.branches.size(), open.manifest_version);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    g_dm = std::getenv("B4_DM") ? std::getenv("B4_DM") : "";
    g_marks = std::getenv("B4_MARKS") ? std::getenv("B4_MARKS") : "";
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s create|verify <dir> [--allow-empty]\n", argv[0]);
        return 64;
    }
    if (std::strcmp(argv[1], "create") == 0) return create_store(argv[2]);
    if (std::strcmp(argv[1], "verify") == 0) {
        bool allow_empty = argc > 3 && std::strcmp(argv[3], "--allow-empty") == 0;
        return verify_store(argv[2], allow_empty);
    }
    return 64;
}
