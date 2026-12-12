// B2 CPU/fault tests for the v2-aware spill manager.  No CUDA, no model.
#include "strata/core/conversation_spill_v2.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
void check(bool ok, std::string what) { check(ok, what.c_str()); }
void check_eq(uint64_t a, uint64_t b, const char* what) {
    if (a != b) std::fprintf(stderr, "  got %llu expected %llu\n", (unsigned long long) a, (unsigned long long) b);
    check(a == b, what);
}
struct LayerSpec { bool indexed = true; int64_t heads = 1, head_dim = 4, idx_dim = 4; };
struct Model { std::vector<LayerSpec> layers; };
Model tiny_model() { return {{{true, 1, 4, 4}, {true, 1, 4, 4}, {false, 1, 4, 4}}}; }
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
void fill(ConversationBuffer& b, size_t n, const std::function<uint8_t(size_t)>& fn) {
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
    return 0;
}
ConversationCheckpoint state_for(const Model& model, uint64_t tokens, uint64_t seed) {
    ConversationCheckpoint c;
    for (uint64_t i = 0; i < tokens; ++i) c.ids.push_back((int32_t) (1000 + i));
    if (tokens > 2) c.imgs.push_back({2, 0x1234});
    fill_vec(c.gdn, 64, [&](size_t i) { return det(seed, 0, 4, 0, 0, 0, (int) i); });
    fill_vec(c.ple, 16, [&](size_t i) { return det(seed, 1, 4, 0, 0, 0, (int) i); });
    fill_vec(c.tails, 32, [&](size_t i) { return det(seed, 2, 4, 0, 0, 0, (int) i); });
    fill_vec(c.block_pos, 8, [&](size_t i) { return det(seed, 3, 4, 0, 0, 0, (int) i); });
    size_t nidx = 0;
    for (const auto& l : model.layers) if (l.indexed) ++nidx;
    c.dead.resize(nidx * 16);
    size_t at = 0;
    for (size_t li = 0; li < model.layers.size(); ++li) {
        if (!model.layers[li].indexed) continue;
        for (uint64_t b = 0; b < 16; ++b) c.dead[at + (size_t) b] = det(seed, (int) li, 4, tokens / 4, 0, 0, (int) b);
        at += 16;
    }
    c.used = 17;
    return c;
}
SavedConversation make_image(const Model& model, uint64_t tokens, uint64_t seed,
                             const std::vector<uint64_t>& checkpoint_tokens = {}) {
    SavedConversation img;
    for (size_t i = 0; i < img.geometry.size(); ++i) img.geometry[i] = 10 + (int64_t) i;
    img.layer_lo = 0;
    img.layer_hi = (int64_t) model.layers.size();
    img.cvec = true;
    img.live = state_for(model, tokens, seed);
    for (uint64_t t : checkpoint_tokens) img.checkpoints.push_back(state_for(model, t, seed));
    img.kv.resize(model.layers.size());
    const uint64_t cells = ((tokens + 3) / 4) * 4;
    for (size_t li = 0; li < model.layers.size(); ++li) {
        const auto& l = model.layers[li];
        auto& kv = img.kv[li];
        kv.format = 1; kv.cells = (int64_t) cells;
        kv.heads = l.heads; kv.head_dim = l.head_dim; kv.page_size = 4;
        kv.pooled_rows = l.indexed ? (int64_t) (tokens / 4 + 1) : 0;
        kv.idx_dim = l.idx_dim;
        for (int p = 0; p < 4; ++p) {
            const uint64_t bpc = part_bpc(l, p);
            const uint64_t page_bytes = bpc * 4;
            ConversationBuffer* b = p == 0 ? &kv.k : p == 1 ? &kv.v : p == 2 ? &kv.k_scale : &kv.v_scale;
            fill(*b, (size_t) (cells * bpc), [&](size_t off) {
                const uint64_t pg = off / (page_bytes ? page_bytes : 1);
                const uint64_t in_page = page_bytes ? off % page_bytes : 0;
                const uint64_t per_head_cell = l.heads ? bpc / (uint64_t) l.heads : 0;
                const int head = per_head_cell ? (int) (in_page / (per_head_cell * 4)) : 0;
                const uint64_t cell = per_head_cell ? (in_page % (per_head_cell * 4)) / per_head_cell : 0;
                const int byte = per_head_cell ? (int) (in_page % per_head_cell) : 0;
                return det(seed, (int) li, p, pg, head, (int) cell, byte);
            });
        }
        if (l.indexed) {
            const uint64_t rb = (uint64_t) l.idx_dim * 4;
            fill(kv.pooled, (size_t) ((tokens / 4 + 1) * rb), [&](size_t off) {
                return det(seed, (int) li, 4, off / rb, 0, 0, (int) (off % rb));
            });
        }
    }
    return img;
}
delta::StoreIdentity identity_for(const SavedConversation& img, uint64_t model = 0x12345678, uint64_t config = 0xABCDEF) {
    SessionFileIdentity f{model, config};
    delta::StoreIdentity id = delta::store_identity_for(img, f);
#ifdef STRATA_WITH_LOOP
    id.loop_key = img.loop_key;
#endif
    return id;
}
std::string mkdtemp_dir() {
    char tmpl[] = "/tmp/strata-spill-v2-XXXXXX";
    char* p = ::mkdtemp(tmpl);
    check(p != nullptr, "mkdtemp");
    return p;
}
void mutate_after(SavedConversation& img, uint64_t from, int32_t add) {
    for (size_t i = (size_t) from; i < img.live.ids.size(); ++i) img.live.ids[i] += add;
}
bool is_prefix(const std::vector<int32_t>& p, const std::vector<int32_t>& f) {
    return f.size() >= p.size() && std::equal(p.begin(), p.end(), f.begin());
}
}  // namespace

namespace {
bool put(ConversationSpillV2& s, const SavedConversation& img, const delta::StoreIdentity& id,
         const delta::StoreProvenance* prov, std::string& e, delta::AppendOptions opt = {},
         delta::StatePolicy policy = delta::StatePolicy::exact,
         ConversationSpillV2::PutResult* result = nullptr, bool allow_branch = true,
         bool prefix_fallback = true, bool use_image_store = true) {
    return s.put(img, id, prov, e, opt, policy, result, allow_branch, prefix_fallback, use_image_store);
}
bool take(ConversationSpillV2& s, uint64_t serial, const delta::StoreIdentity& id, SavedConversation& out,
          std::string& e, delta::StoreStatus* st = nullptr, uint64_t target = 0, uint64_t epoch = 0) {
    return s.take_serial(serial, id, {}, out, e, st, target, {}, epoch);
}
delta::StoreProvenance prov_from(const ConversationSpillV2::Entry& e) {
    delta::StoreProvenance p;
    p.store_id = e.store_id;
    p.base_image_id = e.branches.empty() ? 0 : e.branches[0].head_commit_id;
    p.head_tokens = e.head_tokens;
    p.head_kv_chain_id = e.provenance.head_kv_chain_id;
    p.first_dirty = e.head_tokens;
    p.chain = e.provenance.chain;
    return p;
}
}  // namespace

int main() {
    Model model = tiny_model();
    const uint64_t cap = 64ull << 20;
    std::string e;

    // P0-A: structural probe tries active then previous; corrupt only when neither parses.
    {
        std::string d = mkdtemp_dir();
        fs::path p = fs::path(d) / "chat.bin";
        SavedConversation base = make_image(model, 6, 1, {4});
        delta::StoreIdentity id = identity_for(base);
        std::vector<SessionKvSource> src;
        check(delta::store_image_sources(base, src, e), e);
        delta::AppendInput in;
        in.meta = &base; in.kv = &src; in.live_tokens = 6; in.include_state = true;
        delta::AppendResult ar;
        check(delta::store_append(p.string(), id, in, {}, ar, e), e);
        SavedConversation live = make_image(model, 7, 1);
        check(delta::store_image_sources(live, src, e), e);
        delta::AppendInput in2;
        in2.meta = &live; in2.kv = &src; in2.live_tokens = 7;
        in2.unchanged_tokens = 6; in2.base_image_id = ar.commit_id; in2.kv_chain_id = ar.kv_chain_id;
        in2.include_state = true;
        check(delta::store_append(p.string(), id, in2, {}, ar, e), e);
        const fs::path store = delta::store_directory(p.string());
        std::vector<uint8_t> hb;
        {
            std::ifstream f(store / "head", std::ios::binary);
            hb.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        check(hb.size() == 8192, "head size");
        hb[4096 + 48] ^= 0xff;
        {
            std::ofstream f(store / "head", std::ios::binary | std::ios::trunc);
            f.write((char*) hb.data(), hb.size());
        }
        delta::StoreProbe probe;
        check(delta::store_probe(p.string(), probe, e), e);
        check(probe.exists && !probe.corrupt, "probe falls back to the previous head slot");
        delta::OpenResult o;
        check(delta::store_open(p.string(), id, false, {}, o, e), "store_open falls back");
        hb[48] ^= 0xff;
        {
            std::ofstream f(store / "head", std::ios::binary | std::ios::trunc);
            f.write((char*) hb.data(), hb.size());
        }
        check(delta::store_probe(p.string(), probe, e), e);
        check(probe.corrupt, "probe corrupt only when both slots fail");
        fs::remove_all(d);
    }

    // P0-C: corrupt is structural only; stale target and identity are not corrupt.
    {
        std::string d = mkdtemp_dir();
        fs::path p = fs::path(d) / "chat.bin";
        SavedConversation base = make_image(model, 8, 2, {4});
        delta::StoreIdentity id = identity_for(base);
        std::vector<SessionKvSource> src;
        check(delta::store_image_sources(base, src, e), e);
        delta::AppendInput in;
        in.meta = &base; in.kv = &src; in.live_tokens = 8; in.include_state = true;
        delta::AppendResult ar;
        check(delta::store_append(p.string(), id, in, {}, ar, e), e);
        delta::StoreStatus st;
        delta::RestorePlan plan;
        SavedConversation out;
        check(!delta::store_plan_restore(p.string(), id, 9, {}, plan, e, &st), "target beyond head refused");
        check(!st.corrupt, "stale target is not corrupt");
        st = {};
        check(!delta::store_plan_restore(p.string(), identity_for(base, 0x12345678, 0xDEAD), 8, {}, plan, e, &st),
              "foreign identity plan refused");
        check(!st.corrupt, "foreign identity is not corrupt");
        // Corrupt a segment payload; plan may succeed (metadata) but restore must mark corrupt.
        fs::path seg;
        for (const auto& ent : fs::directory_iterator(delta::store_directory(p.string())))
            if (ent.path().extension() == ".kv") { seg = ent.path(); break; }
        check(!seg.empty(), "segment exists");
        {
            std::fstream f(seg, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0;
            f.seekg(-1, std::ios::end); f.read(&c, 1); f.clear(); f.seekp(-1, std::ios::end);
            c ^= 0x5a; f.write(&c, 1);
        }
        st = {};
        const bool cr = delta::store_restore(p.string(), id, 8, true, {}, out, &plan, nullptr, e, &st);
        check(!cr, "corrupt segment restore refused");
        check(st.corrupt, "corrupt segment sets StoreStatus.corrupt");
        fs::remove_all(d);
    }

    // v1/v2 coexistence, own/foreign adopt, take both kinds.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation v1img = make_image(model, 5, 3, {2});
        const SessionFileIdentity sid{0x12345678, 0xABCDEF};
        {
            ConversationSpill v1;
            size_t cleaned = 0, adopted = 0;
            check(v1.open(root, cap, e, &cleaned, &sid, &adopted), e);
            const uint64_t beats0 = progress().beats.load(std::memory_order_relaxed);
            check(v1.put(v1img, sid, e), e);
            check(progress().beats.load(std::memory_order_relaxed) > beats0, "progress: v1 spill write beats");
        }
        SavedConversation base = make_image(model, 8, 4, {4});
        delta::StoreIdentity id = identity_for(base);
        {
            ConversationSpillV2 s;
            size_t cleaned = 0, adopted = 0;
            check(s.open(root, cap, id, e, &cleaned, &adopted), e);
            check_eq(adopted, 1, "adopt v1 entry");
            check_eq(s.size(), 1, "one v1 entry");
            auto m = s.best(v1img.live.ids, v1img.live.imgs, true);
            check_eq(m.tokens, 5, "best finds v1 live");
            SavedConversation out;
            const uint64_t rbeats = progress().beats.load(std::memory_order_relaxed);
            check(take(s, m.serial, id, out, e), e);
            check(progress().beats.load(std::memory_order_relaxed) > rbeats, "progress: v1 restore read beats");
            check(out.live.ids == v1img.live.ids, "v1 take round-trip");
            check(s.put(base, id, nullptr, e), e);
            check_eq(s.size(), 2, "v1 + v2 coexist");
            auto e1 = s.find(1);
            check(e1 && e1->kind == ConversationSpillV2::Kind::v1, "serial 1 remains v1");
            check(s.find(2) && s.find(2)->kind == ConversationSpillV2::Kind::v2, "v2 gets a fresh serial");
        }
        {
            ConversationSpillV2 s;
            size_t adopted = 0;
            check(s.open(root, cap, id, e, nullptr, &adopted), e);
            check_eq(adopted, 2, "adopt v1 + v2 after restart");
            check_eq(s.size(), 2, "both kinds adopted");
            auto m = s.best(base.live.ids, base.live.imgs, true);
            check_eq(m.serial, 2, "best prefers the v2 head");
            SavedConversation out;
            check(take(s, 2, id, out, e), e);
            check(out.live.ids == base.live.ids, "v2 take after restart");
        }
        fs::remove_all(d);
    }

    // Append/branch through the spill manager with provenance; no prefix rewrite.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 5, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        auto f = s.find(1);
        check(f.has_value(), "base entry");
        delta::StoreProvenance p = prov_from(*f);
        // snapshot old payload
        std::map<std::string, std::pair<uint64_t, std::string>> before;
        for (const auto& ent : fs::directory_iterator(f->store)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.rfind("s-", 0) != 0 && fn.rfind("st-", 0) != 0 && fn.rfind("base-v1.", 0) != 0) continue;
            std::ifstream fi(ent.path(), std::ios::binary);
            std::string b((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
            before[ent.path().filename().string()] = {ent.file_size(), b};
        }
        SavedConversation live = make_image(model, 10, 5, {4, 8});
        ConversationSpillV2::PutResult put_result;
        check(put(s, live, id, &p, e, {}, delta::StatePolicy::exact, &put_result), e);
        check_eq(put_result.serial, 1, "put result serial");
        check_eq(put_result.head_tokens, 10, "put result head");
        auto f2 = s.find(1);
        check(f2 && f2->head_tokens == 10, "append updates the head");
        for (const auto& [n, old] : before) {
            fs::path q = f->store / n;
            if (!fs::exists(q)) continue;
            std::ifstream fi(q, std::ios::binary);
            std::string b((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
            check(b == old.second, ("old payload unchanged: " + n).c_str());
        }
        SavedConversation out;
        delta::RestorePlan take_plan;
        check(s.take_serial(1, id, {}, out, e, nullptr, 0, {}, 0, &take_plan), e);
        check_eq(take_plan.head_tokens, 10, "take returns the plan/checkpoint table");
        check(!take_plan.checkpoints.empty(), "take plan carries checkpoints");
        check(out.live.ids == live.live.ids, "append take");

        // Branch at D=4 from a restore at 4.
        delta::StoreProvenance bp;
        bp.store_id = f2->store_id;
        delta::RestorePlan plan;
        (void) 0;
        check(delta::store_plan_restore(f2->file, id, 8, {}, plan, e), e);
        bp.base_image_id = plan.base_image_id;
        bp.head_tokens = plan.restore_tokens;
        bp.head_kv_chain_id = plan.kv_chain_id;
        bp.first_dirty = plan.restore_tokens;
        bp.chain = plan.chain;
        SavedConversation fork = make_image(model, 9, 5, {8});
        mutate_after(fork, 8, 3000);
        check(put(s, fork, id, &bp, e), e);
        auto f3 = s.find(1);
        check(f3 && f3->head_tokens == 9 && f3->branches.size() == 2, "branch adds a child branch");
        {
            delta::RestorePlan p2;
            delta::StoreStatus st2;
            std::string pe;
            const bool pok = delta::store_plan_restore(f3->file, id, 0, {}, p2, pe, &st2);
        }
        SavedConversation child;
        check(take(s, 1, id, child, e), e);
        check(child.live.ids == fork.live.ids, "branch take");
        fs::remove_all(d);
    }

    // Sidecar: missing rebuild, mismatched store_id quarantine.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 6, {4});
        delta::StoreIdentity id = identity_for(base);
        {
            ConversationSpillV2 s;
            const bool ok = s.open(root, cap, id, e);
            check(ok, e);
            check(put(s, base, id, nullptr, e), e);
            auto f = s.find(1);
            check(fs::exists(f->sidecar), "SPM3 sidecar written");
            delta::SidecarV2 sc;
            check(s.read_sidecar(f->sidecar, sc, e), e);
            check(!sc.store_id.zero() && sc.epoch == f->epoch, "sidecar store_id/epoch");
            fs::remove(f->sidecar);
        }
        {
            ConversationSpillV2 s;
            size_t adopted = 0;
            check(s.open(root, cap, id, e, nullptr, &adopted), e);
            check_eq(adopted, 1, "missing sidecar adopts the store");
            auto f = s.find(1);
            check(f && fs::exists(f->sidecar), "missing sidecar rebuilt");
            delta::SidecarV2 sc;
            check(s.read_sidecar(f->sidecar, sc, e), e);
            sc.epoch = 7;
            check(delta::sidecar_write(f->sidecar.string(), sc, e), e);
        }
        {
            ConversationSpillV2 s;
            check(s.open(root, cap, id, e), e);
            auto f = s.find(1);
            check(f && f->epoch == 7, "SPM3 sidecar epoch adopted");
            SavedConversation out;
            delta::StoreStatus st;
            check(s.take_serial(1, id, {}, out, e, &st, 0, {}, 7), "take with the sidecar epoch");
            check(!s.take_serial(1, id, {}, out, e, &st, 0, {}, 6), "stale sidecar epoch is a miss");
        }
        fs::remove_all(d);
    }

    // Epoch/tombstone: drop cannot be resurrected; serials are not reused.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 7, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        auto f = s.find(1);
        check(f.has_value(), "epoch base");
        delta::StoreProvenance p = prov_from(*f);
        SavedConversation live = make_image(model, 10, 7, {4, 8});
        std::atomic<bool> payload_started{false}, release_payload{false};
        std::atomic<int> put_rc{-1}, drop_rc{-1};
        delta::AppendOptions opt;
        opt.fault = [&](const char* step) -> int {
            if (std::string(step) == "payload_done") {
                payload_started.store(true);
                while (!release_payload.load()) ::usleep(1000);
            }
            return 0;
        };
        std::thread writer([&] { put_rc.store(put(s, live, id, &p, e, opt) ? 1 : 0); });
        for (int i = 0; i < 5000 && !payload_started.load(); ++i) ::usleep(1000);
        check(payload_started.load(), "epoch writer reached the payload phase");
        std::thread dropper([&] { drop_rc.store(s.drop_serial(1) ? 1 : 0); });
        ::usleep(10000);
        release_payload.store(true);
        writer.join();
        dropper.join();
        check_eq(drop_rc.load(), 1, "drop during put completes");
        check(!s.find(1).has_value() && s.size() == 0, "dropped entry is not resurrected");
        check(s.epoch_of(1) > 0, "drop increments the serial epoch");
        s.close();
        ConversationSpillV2 sr;
        size_t readopted = 0;
        check(sr.open(root, cap, id, e, nullptr, &readopted), e);
        check_eq(readopted, 0, "restart does not resurrect a dropped writer");
        check(!sr.find(1).has_value(), "restart sees no dropped entry");
        SavedConversation base2 = make_image(model, 6, 8);
        check(put(s, base2, id, nullptr, e), e);
        auto f2 = s.find(2);
        check(f2.has_value(), "new base gets a fresh serial");
        const uint64_t e2 = s.epoch_of(2);
        s.clear();
        check_eq(s.size(), 0, "clear drops every own entry");
        check(s.epoch_of(2) > e2, "clear increments the entry epoch");
        check(!s.find(2).has_value(), "clear does not resurrect");
        fs::remove_all(d);
    }

    // Corrupt store: take quarantines/drops only corrupt; stale target/memory keep.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 9, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        auto f = s.find(1);
        fs::path seg;
        for (const auto& ent : fs::directory_iterator(f->store))
            if (ent.path().extension() == ".kv") { seg = ent.path(); break; }
        check(!seg.empty(), "corrupt segment candidate");
        {
            std::fstream fi(seg, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0; fi.seekg(-1, std::ios::end); fi.read(&c, 1); fi.clear(); fi.seekp(-1, std::ios::end);
            c ^= 0x5a; fi.write(&c, 1);
        }
        SavedConversation out;
        delta::StoreStatus st;
        check(!take(s, 1, id, out, e, &st), "corrupt take refused");
        check(st.corrupt, "corrupt take status");
        check(!s.find(1).has_value(), "corrupt store dropped");
        // Fresh store: stale target and memory refusal keep the entry.
        SavedConversation healthy = make_image(model, 8, 10, {4});
        check(put(s, healthy, id, nullptr, e), e);
        auto h = s.find(2);
        check(h.has_value(), "healthy entry");
        st = {};
        check(!take(s, 2, id, out, e, &st, 99), "stale target refused");
        check(!st.corrupt && s.find(2).has_value(), "stale target keeps the healthy store");
        SessionReadLimits limits;
        limits.admit = [](uint64_t, std::string& why) { why = "test memory"; return false; };
        st = {};
        check(!s.take_serial(2, id, limits, out, e, &st), "memory refusal");
        check(!st.corrupt && s.find(2).has_value(), "memory refusal keeps the healthy store");
        fs::remove_all(d);
    }


    // Missing segment is structural corrupt; missing/corrupt state is a per-target fallback.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 11, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        auto f = s.find(1);
        fs::path seg;
        for (const auto& ent : fs::directory_iterator(f->store))
            if (ent.path().extension() == ".kv") { seg = ent.path(); break; }
        check(!seg.empty(), "missing segment candidate");
        fs::remove(seg);
        SavedConversation out;
        delta::StoreStatus st;
        check(!take(s, 1, id, out, e, &st), "missing segment take refused");
        check(st.corrupt, "missing segment is corrupt");
        check(!s.find(1).has_value(), "missing segment store quarantined/dropped");

        // No checkpoint: only the head state. Corrupt it -> cold 0, store kept.
        SavedConversation head_only = make_image(model, 8, 12, {});
        check(put(s, head_only, id, nullptr, e), e);
        auto fh = s.find(2);
        fs::path hstate;
        for (const auto& ent : fs::directory_iterator(fh->store))
            if (ent.path().extension() == ".state") { hstate = ent.path(); break; }
        check(!hstate.empty(), "head state candidate");
        {
            std::fstream fi(hstate, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0; fi.seekg(-1, std::ios::end); fi.read(&c, 1); fi.clear(); fi.seekp(-1, std::ios::end);
            c ^= 0x33; fi.write(&c, 1);
        }
        st = {};
        delta::RestorePlan fallback_plan;
        check(s.take_serial(2, id, {}, out, e, &st, 0, {}, 0, &fallback_plan), "corrupt head state falls back");
        check(!st.corrupt, "corrupt head state is not store corrupt");
        check_eq(fallback_plan.restore_tokens, 0, "corrupt head state cold anchor");
        check(s.find(2).has_value(), "corrupt head state keeps the store");

        // Checkpointed store: remove one state blob; take at head either uses head or a valid anchor, store kept.
        SavedConversation with_ck = make_image(model, 8, 13, {4});
        mutate_after(with_ck, 0, 5000);
        for (auto& c : with_ck.checkpoints) for (auto& t : c.ids) t += 5000;
        check(put(s, with_ck, id, nullptr, e), e);
        auto fc = s.find(3);
        std::vector<fs::path> states;
        for (const auto& ent : fs::directory_iterator(fc->store))
            if (ent.path().extension() == ".state") states.push_back(ent.path());
        check(states.size() >= 2, "checkpoint states present");
        fs::remove(states.front());
        st = {};
        SavedConversation anchor_out;
        delta::RestorePlan anchor_plan;
        check(s.take_serial(3, id, {}, anchor_out, e, &st, 0, {}, 0, &anchor_plan),
              "missing old state falls back");
        check(!st.corrupt && s.find(3).has_value(), "missing old state keeps the store");
        check(anchor_plan.restore_tokens == 8 || anchor_plan.restore_tokens == 4,
              "missing old state restores head or anchor");

        // Restart/adopt with a missing state blob: still listed, not quarantined.
        s.close();
        ConversationSpillV2 sr;
        size_t adopted = 0;
        check(sr.open(root, cap, id, e, nullptr, &adopted), e);
        check_eq(adopted, 2, "state-fallback stores survive restart");
        check_eq(sr.size(), 2, "state-fallback stores are not quarantined");
        fs::remove_all(d);
    }

    // Adopt a store whose segment vanished: corrupt/quarantine, not foreign, no resurrection on restart.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 13, {4});
        delta::StoreIdentity id = identity_for(base);
        fs::path fp;
        {
            ConversationSpillV2 s;
            check(s.open(root, cap, id, e), e);
            check(put(s, base, id, nullptr, e), e);
            auto f = s.find(1);
            fp = f->store.parent_path();
            fs::path seg;
            for (const auto& ent : fs::directory_iterator(f->store))
                if (ent.path().extension() == ".kv") { seg = ent.path(); break; }
            check(!seg.empty(), "adopt missing segment candidate");
            fs::remove(seg);
        }
        ConversationSpillV2 s2;
        size_t adopted = 0;
        check(s2.open(root, cap, id, e, nullptr, &adopted), e);
        check_eq(adopted, 0, "missing-segment store is not adopted");
        check_eq(s2.size(), 0, "missing-segment store is not listed");
        check_eq(s2.foreign_size(), 0, "missing segment is corrupt, not foreign");
        const fs::path qroot = root.parent_path() / (fp.filename().string() + ".quarantine");
        check(fs::exists(qroot), "quarantine path is outside the spill root");
        fs::remove_all(d);
        std::error_code ec;
        fs::remove_all(qroot, ec);
    }
    // best must match images and cvec/loop, not only token ids.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        const delta::StoreIdentity id = identity_for(make_image(model, 8, 100, {4}));
        const fs::path fp = root / spill_detail::persist_name(id.files.model);
        fs::create_directories(fp);
        SavedConversation a = make_image(model, 8, 100, {4});
        SavedConversation b = a;
        b.live.imgs[0].hash = 0x9999;
        std::vector<SessionKvSource> as, bs;
        check(delta::store_image_sources(a, as, e), e);
        check(delta::store_image_sources(b, bs, e), e);
        for (int i = 0; i < 2; ++i) {
            SavedConversation& img = i == 0 ? a : b;
            std::vector<SessionKvSource>& src = i == 0 ? as : bs;
            delta::AppendInput in;
            in.meta = &img; in.kv = &src; in.live_tokens = 8; in.include_state = true;
            delta::AppendResult ar;
            check(delta::store_append((fp / ("conv-" + std::to_string(i + 1))).string(), id, in, {}, ar, e), e);
        }
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        auto ma = s.best(a.live.ids, a.live.imgs, true);
        auto mb = s.best(b.live.ids, b.live.imgs, true);
        check_eq(ma.serial, 1, "best matches image A");
        check_eq(mb.serial, 2, "best matches image B");
        check_eq(s.best(a.live.ids, {ConversationImageKey{2, 0x7777}}, true).tokens, 0, "different images do not match");
        check_eq(s.best(a.live.ids, a.live.imgs, false).tokens, 0, "cvec mismatch does not match");
        check_eq(s.best(a.live.ids, a.live.imgs, true, 77).tokens, 0, "loop mismatch does not match");
        fs::remove_all(d);
    }


    // B3 provenance flow: PutResult/chain -> SavedConversation.store -> append -> take out.store/checkpoints.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 120, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        ConversationSpillV2::PutResult base_pr;
        check(put(s, base, id, nullptr, e, {}, delta::StatePolicy::exact, &base_pr), e);
        check(!base_pr.chain.empty(), "B3 PutResult carries the chain");
        SavedConversation out;
        delta::RestorePlan plan;
        check(s.take_serial(1, id, {}, out, e, nullptr, 0, {}, 0, &plan), e);
        check(!out.store.store_id.zero(), "B3 take sets image.store store_id");
        check_eq(out.store.head_tokens, 8, "B3 take provenance head");
        check(!out.checkpoints.empty(), "B3 take returns checkpoint table");

        delta::StoreProvenance p;
        p.store_id = base_pr.store_id;
        p.base_image_id = base_pr.commit_id;
        p.head_tokens = base_pr.head_tokens;
        p.head_kv_chain_id = base_pr.kv_chain_id;
        p.first_dirty = base_pr.head_tokens;
        p.chain = base_pr.chain;
        SavedConversation live = make_image(model, 10, 120, {4, 8});
        live.store = p;
        ConversationSpillV2::PutResult append_pr;
        check(put(s, live, id, nullptr, e, {}, delta::StatePolicy::exact, &append_pr), e);
        check_eq(append_pr.head_tokens, 10, "B3 SavedConversation.store appends");
        check(append_pr.serial == 1, "B3 append keeps the serial");
        ConversationKvReuse reuse;
        reuse.store = p;
        check(reuse.store.store_id == p.store_id && reuse.store.head_tokens == p.head_tokens,
              "B3 ConversationKvReuse carries provenance");
        ConversationCache cache(64ull << 20, 2);
        std::vector<ConversationKv> kvcopy = live.kv;
#ifdef STRATA_WITH_LOOP
        cache.retain(std::move(kvcopy), 10, {}, live.live.ids, 0);
        auto cached_reuse = cache.take_reuse_for(live.live.ids, 0);
#else
        cache.retain(std::move(kvcopy), 10, {}, live.live.ids);
        auto cached_reuse = cache.take_reuse_for(live.live.ids);
#endif
        cached_reuse.store = p;
        check(cached_reuse.store.store_id == p.store_id && !cached_reuse.kv.empty(),
              "B3 cache reuse carries K/V and provenance");
        SpillCost cost;
        check(cost.worth_append(8192, 105644032), "B3 worth_append: an 8k delta pays");
        check(!cost.worth_append(0, 0), "B3 worth_append: no delta is not worth");

        // A shorter image against the same store is richer/equal: true, a richer result, and no write.
        SavedConversation shorter = make_image(model, 8, 120, {4});
        shorter.store = p;
        ConversationSpillV2::PutResult richer;
        check(put(s, shorter, id, nullptr, e, {}, delta::StatePolicy::exact, &richer, false), e);
        check(richer.kind == delta::AppendKind::richer, "B3 richer no-op kind");
        check(!richer.wrote(), "B3 richer no-op writes nothing");
        check_eq(richer.serial, 1, "B3 richer keeps the serial");
        check_eq(richer.head_tokens, 10, "B3 richer reports the store head");
        check_eq(s.find(1)->head_tokens, 10, "B3 richer leaves the store head");

        // Restore -> reuse -> append again: take returns the new bound, and the next park extends it.
        SavedConversation live2 = make_image(model, 12, 120, {4, 8});
        live2.store = out.store;
        ConversationSpillV2::PutResult append2;
        check(put(s, live2, id, nullptr, e, {}, delta::StatePolicy::exact, &append2), e);
        check(append2.serial == 1, "B3 restore-bound append keeps the serial");
        check_eq(append2.head_tokens, 12, "B3 restore-bound append head");
        SavedConversation out2;
        delta::RestorePlan plan2;
        check(s.take_serial(1, id, {}, out2, e, nullptr, 0, {}, 0, &plan2), e);
        check(out2.live.ids == live2.live.ids, "B3 restore-bound append take");
        check_eq(out2.store.head_tokens, 12, "B3 take returns the appended bound");
        check(!out2.store.chain.empty(), "B3 take returns the chain");
        fs::remove_all(d);
    }

    // B3 no prefix rewrite: a branch/rewind image is refused with allow_branch=false and the store is kept.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 10, 130, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        ConversationSpillV2::PutResult base_pr;
        check(put(s, base, id, nullptr, e, {}, delta::StatePolicy::exact, &base_pr), e);
        SavedConversation fork = make_image(model, 12, 130, {4});
        mutate_after(fork, 4, 9000);   // diverges at 4
        delta::StoreProvenance fp;
        fp.store_id = base_pr.store_id;
        fp.base_image_id = base_pr.commit_id;
        fp.head_tokens = base_pr.head_tokens;
        fp.head_kv_chain_id = base_pr.kv_chain_id;
        fp.first_dirty = base_pr.head_tokens;
        fp.chain = base_pr.chain;
        std::string fe;
        check(!put(s, fork, id, &fp, fe, {}, delta::StatePolicy::exact, nullptr, false),
              "B3 branch/rewrite refused in append-only mode");
        check(!fe.empty(), "B3 branch refusal has a reason");
        check_eq(s.size(), 1, "B3 branch refusal adds no base");
        check_eq(s.find(1)->head_tokens, 10, "B3 branch refusal keeps the store head");
        SavedConversation out;
        check(s.take_serial(1, id, {}, out, e), e);
        check(out.live.ids == base.live.ids, "B3 branch refusal store still restores");
        fs::remove_all(d);
    }

    // B3 exact-prefix append: weak provenance appends only after checking the store's pages; a bad
    // prefix is refused and the old head stays.  No full prefix is rewritten in either case.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 140, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        SavedConversation first = make_image(model, 10, 140, {4, 8});
        check(put(s, first, id, nullptr, e), e);
        SavedConversation restored;
        delta::RestorePlan rplan;
        check(s.take_serial(1, id, {}, restored, e, nullptr, 0, {}, 0, &rplan), e);
        delta::StoreProvenance weak = restored.store;
        weak.first_dirty = 0;   // the engine lost the reuse proof: store_append must check the pages
        SavedConversation next = make_image(model, 12, 140, {4, 8});
        ConversationSpillV2::PutResult exact_pr;
        check(put(s, next, id, &weak, e, {}, delta::StatePolicy::exact, &exact_pr, false), e);
        check(exact_pr.kind == delta::AppendKind::appended, "B3 exact-check append kind");
        check_eq(exact_pr.head_tokens, 12, "B3 exact-check append head");
        check(exact_pr.prefix_bytes_checked > 0, "B3 exact-check append verified the prefix");
        check_eq(s.size(), 1, "B3 exact-check append adds no base");

        // The same weak proof with a corrupted prefix K/V is refused: the store head and entry remain.
        SavedConversation bad = make_image(model, 14, 140, {4, 8});
        bad.kv[0].k.visit(0, 1, [](uint8_t* p, size_t, size_t) { p[0] ^= 0xff; return true; });
        weak.first_dirty = 0;
        std::string be;
        check(!put(s, bad, id, &weak, be, {}, delta::StatePolicy::exact, nullptr, false),
              "B3 exact-check refuses a corrupt prefix");
        check_eq(s.size(), 1, "B3 exact-check refusal adds no base");
        check_eq(s.find(1)->head_tokens, 12, "B3 exact-check refusal keeps the head");
        SavedConversation out;
        check(s.take_serial(1, id, {}, out, e), e);
        check(out.live.ids == next.live.ids, "B3 exact-check refusal store still restores");
        fs::remove_all(d);
    }

    // B3 direct spill: the first park is a base, later parks append to the same serial.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 150, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        ConversationSpillV2::PutResult first;
        check(put(s, base, id, nullptr, e, {}, delta::StatePolicy::exact, &first), e);
        check(first.kind == delta::AppendKind::base, "B3 direct spill first is a base");
        check(first.wrote() && first.kv_bytes > 0 && first.state_bytes > 0, "B3 base reports written bytes");
        SavedConversation live = make_image(model, 12, 150, {4, 8});
        delta::StoreProvenance p;
        p.store_id = first.store_id;
        p.base_image_id = first.commit_id;
        p.head_tokens = first.head_tokens;
        p.head_kv_chain_id = first.kv_chain_id;
        p.first_dirty = first.head_tokens;
        p.chain = first.chain;
        ConversationSpillV2::PutResult second;
        check(put(s, live, id, &p, e, {}, delta::StatePolicy::exact, &second), e);
        check(second.kind == delta::AppendKind::appended, "B3 direct spill second is an append");
        check(second.serial == first.serial, "B3 direct spill keeps the serial");
        check(second.kv_bytes > 0 && second.state_bytes > 0 && second.metadata_bytes > 0,
              "B3 append reports its delta bytes");
        check_eq(s.size(), 1, "B3 direct spill did not create a second base");
        check_eq(s.find(first.serial)->head_tokens, 12, "B3 direct spill head advanced");

        // live_store may lag one background write: the entry's current head replaces the old bound only when
        // the retained K/V is unchanged through it.
        delta::StoreProvenance lag = p;
        lag.first_dirty = 12;
        delta::StoreProvenance up;
        auto e12 = s.find(first.serial);
        check(e12.has_value(), "B3 lag entry present");
        check(ConversationSpillV2::upgrade_provenance(lag, *e12, up), "B3 lagging bound upgrades through the new head");
        check_eq(up.head_tokens, 12, "B3 upgraded bound head");
        lag.first_dirty = 8;
        check(!ConversationSpillV2::upgrade_provenance(lag, *e12, up),
              "B3 lagging bound is not upgraded without unchanged K/V");
        SavedConversation next = make_image(model, 14, 150, {4, 8, 12});
        up.first_dirty = 12;
        ConversationSpillV2::PutResult third;
        check(put(s, next, id, &up, e, {}, delta::StatePolicy::exact, &third, false), e);
        check_eq(third.head_tokens, 14, "B3 upgraded bound appends");
        fs::remove_all(d);
    }

    // B3 restore at an older state-backed checkpoint: B3 has no branch policy, so the park is
    // refused, but a healthy store is never dropped (B4 can branch later).
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 10, 160, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        SavedConversation at4;
        delta::RestorePlan at4_plan;
        check(s.take_serial(1, id, {}, at4, e, nullptr, 4, {}, 0, &at4_plan), e);
        check_eq(at4_plan.restore_tokens, 4, "B3 older checkpoint restores");
        check(at4.store.proves_prefix(), "B3 older checkpoint provenance");
        SavedConversation live = make_image(model, 12, 160, {4, 8});
        std::string re;
        check(!put(s, live, id, &at4.store, re, {}, delta::StatePolicy::exact, nullptr, false),
              "B3 append from an older checkpoint is refused in append-only mode");
        check(s.find(1).has_value(), "B3 older-checkpoint refusal keeps the store");
        check_eq(s.find(1)->head_tokens, 10, "B3 older-checkpoint refusal keeps the head");
        SavedConversation out;
        check(s.take_serial(1, id, {}, out, e), e);
        check(out.live.ids == base.live.ids, "B3 older-checkpoint refusal store still restores");
        fs::remove_all(d);
    }

    // B3 placement guard: the v2 root never falls inside the v1 spill root.
    {
        std::string why;
        const fs::path v1 = fs::temp_directory_path() / "strata-v2-guard-v1";
        check(!spill_v2_root_isolated(v1, v1, false, why), "B3 guard rejects the v1 root");
        check(!spill_v2_root_isolated(v1 / "v2", v1, false, why), "B3 guard rejects below the v1 root");
        check(spill_v2_root_isolated("/tmp/strata-v2-spill", "/tmp/strata-v1-spill", false, why),
              "B3 guard accepts an isolated root");
        check(!spill_v2_root_isolated("/tmp/strata-v1-spill", "/tmp/strata-v1-spill", false, why),
              "B3 guard rejects the v1 root");
        check(spill_v2_root_isolated("/tmp/strata-v1-spill", "/tmp/strata-v1-spill", true, why),
              "B3 guard allows an explicit test share");
        check(!spill_v2_root_isolated("", "/tmp/x", false, why), "B3 guard rejects an empty root");
        check(!spill_v2_env_enabled(nullptr), "B3 flag unset is off (v1 default)");
        check(!spill_v2_env_enabled(""), "B3 empty flag is off");
        check(!spill_v2_env_enabled("0"), "B3 flag 0 is off");
        check(spill_v2_env_enabled("1"), "B3 flag 1 is on");
        SavedConversation est = make_image(model, 100, 170);
        const uint64_t d10 = ConversationSpillV2::estimate_delta_bytes(est, 10);
        const uint64_t d50 = ConversationSpillV2::estimate_delta_bytes(est, 50);
        check(d10 > 0 && d10 < d50, "B3 delta estimate scales with the delta");
        check(d50 < (uint64_t) est.bytes() * 2, "B3 delta estimate stays near the image size");
        check(!SpillCost{}.worth_append(0, d10), "B3 delta estimate: a zero delta is not worth");
    }
    // B4 branch/rewind/TRUNC/POVR, drop branch, per-store cap, cvec/loop identity.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 200, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e, {}, delta::StatePolicy::exact, nullptr, false), e);
        auto f = s.find(1);
        check(f.has_value(), "B4 branch base");
        delta::StoreProvenance p = prov_from(*f);
        SavedConversation fork = make_image(model, 10, 200, {4});
        mutate_after(fork, 4, 4000);
        fork.store = p;
        auto bd = ConversationSpillV2::branch_decision(fork, *f, true);
        check(bd.branch && bd.fork_at == 4, "B4 gate: divergence branches at D");
        check(!bd.exact_check, "B4 gate: chain[4] proof needs no page check");
        check(!ConversationSpillV2::branch_decision(fork, *f, false).branch,
              "B4 gate: a stale/background image never branches");
        SavedConversation gap = make_image(model, 10, 200, {4});
        mutate_after(gap, 5, 5000);
        auto gap_bd = ConversationSpillV2::branch_decision(gap, *f, true);
        check(gap_bd.blocked, "B4 gate: missing exact state blocks the fork");
        SavedConversation rewind = make_image(model, 5, 200, {5});
        mutate_after(rewind, 4, 4000);
        for (auto& c : rewind.checkpoints) for (auto& t : c.ids) if (t >= 1004) t += 4000;
        delta::StoreProvenance rwp = prov_from(*f);
        rwp.head_tokens = 5;
        rwp.first_dirty = 5;
        rewind.store = rwp;
        auto rbd = ConversationSpillV2::branch_decision(rewind, *f, true);
        check(rbd.branch && rbd.rewind && rbd.fork_at == 5, "B4 gate: rewind at the restored prefix");
        ConversationSpillV2::PutResult br;
        check(put(s, fork, id, &p, e, {}, delta::StatePolicy::exact, &br, true), e);
        check(br.kind == delta::AppendKind::branched, "B4 spill branch kind");
        check_eq(br.head_tokens, 10, "B4 spill branch head");
        auto fb = s.find(1);
        check(fb && fb->branches.size() == 2, "B4 spill branch list grows");
        check(fb->default_branch == br.branch, "B4 child is default");
        delta::StoreId parent{};
        for (const auto& b : fb->branches) if (!(b.id == br.branch)) parent = b.id;
        check(!parent.zero(), "B4 parent branch id");
        auto mb_parent = s.best(base.live.ids, base.live.imgs, true);
        check(mb_parent.serial == 1 && mb_parent.branch == parent && mb_parent.tokens == 8,
              "B4 best indexes the non-default parent branch");
        auto mb_child = s.best(fork.live.ids, fork.live.imgs, true);
        check(mb_child.serial == 1 && mb_child.branch == br.branch && mb_child.tokens == 10,
              "B4 best indexes the default child branch");
        SavedConversation child_out;
        check(s.take_serial(1, id, {}, child_out, e), e);
        check(child_out.live.ids == fork.live.ids, "B4 child branch restores");
        SavedConversation parent_out;
        check(s.take_serial(1, id, {}, parent_out, e, nullptr, 8, parent), e);
        check_eq(parent_out.live.ids.size(), 8, "B4 parent branch restores");
        // Default branch drop needs a new default; parent (non-default) drops metadata-only.
        check(!s.drop_branch(1, br.branch, {}, e), "B4 default branch drop refused");
        check(s.drop_branch(1, parent, {}, e), e);
        auto fd = s.find(1);
        check(fd && fd->branches.size() == 1, "B4 parent branch dropped");
        check(fd->default_branch == br.branch, "B4 child remains default");
        std::string ce;
        bool dropped_take = s.take_serial(1, id, {}, parent_out, e, nullptr, 8, parent);
        check(!dropped_take, "B4 dropped parent is not addressable");
        // A metadata-only rewind at an unaligned D writes TRUNC + POVR, no K/V.
        SavedConversation rew = make_image(model, 5, 200, {5});
        mutate_after(rew, 4, 4000);
        for (auto& c : rew.checkpoints)
            for (auto& t : c.ids) if (t >= 1004) t += 4000;
        delta::StoreProvenance rp = fd->provenance;
        rp.head_tokens = 5;
        rp.first_dirty = 5;
        ConversationSpillV2::PutResult rr;
        check(put(s, rew, id, &rp, e, {}, delta::StatePolicy::exact, &rr, true), e);
        check(rr.kind == delta::AppendKind::truncated, "B4 spill rewind kind");
        check(rr.povr_written, "B4 unaligned rewind writes POVR");
        check_eq(rr.head_tokens, 5, "B4 rewind head");
        SavedConversation rw_out;
        check(s.take_serial(1, id, {}, rw_out, e), e);
        check_eq(rw_out.live.ids.size(), 5, "B4 rewind restores");
        // The previous head slot now also drops the parent: store GC sweeps only unreachable files; the
        // child/rewind pages and shared segments remain restorable.
        delta::GcResult gr;
        check(s.gc_serial(1, {}, gr, e), e);
        check(gr.files_deleted > 0, "B4 spill GC sweeps retired files");
        SavedConversation after_gc;
        check(s.take_serial(1, id, {}, after_gc, e), e);
        check_eq(after_gc.live.ids.size(), 5, "B4 spill GC keeps reachable child/rewind");
        // Plan-owned fds: a plan made before a second GC still reads afterwards; the store stays healthy.
        delta::RestorePlan preplan;
        check(s.plan_serial(1, id, 0, {}, preplan, e), e);
        delta::GcResult pg;
        check(s.gc_serial(1, {}, pg, e), e);
        SavedConversation plan_img;
        check(delta::store_restore_plan(preplan, {}, plan_img, nullptr, e), e);
        check_eq(plan_img.live.ids.size(), preplan.restore_tokens, "B4 plan fds survive GC");
        // Per-store capacity is checked before the branch payload.
        delta::AppendOptions tight;
        tight.capacity_bytes = 1;   // far below any store
        SavedConversation fork2 = make_image(model, 12, 200, {4});
        mutate_after(fork2, 5, 9000);
        delta::StoreProvenance cp = prov_from(*s.find(1));
        std::string te;
        check(!put(s, fork2, id, &cp, te, tight, delta::StatePolicy::exact, nullptr, true),
              "B4 per-store capacity refuses a branch");
        check(te.find("capacity") != std::string::npos, "B4 capacity reason");
        check(s.find(1).has_value(), "B4 capacity refusal keeps the store");
        fs::remove_all(d);
    }
    {
        // cvec/loop: a different mode gets a new base, never an append into the other mode.
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a = make_image(model, 6, 210);
        delta::StoreIdentity ida = identity_for(a);
        ConversationSpillV2 s;
        check(s.open(root, cap, ida, e), e);
        check(put(s, a, ida, nullptr, e), e);
        SavedConversation b = make_image(model, 6, 211);
        b.cvec = false;
        delta::StoreIdentity idb = identity_for(b);
        check(put(s, b, idb, nullptr, e), e);
        check_eq(s.size(), 2, "B4 cvec mode gets a new base");
        check_eq(s.best(b.live.ids, b.live.imgs, false).serial, 2, "B4 cvec mode best");
        check_eq(s.best(a.live.ids, a.live.imgs, true).serial, 1, "B4 first mode best");
        std::string me;
        check(!put(s, b, ida, nullptr, me), "B4 cvec mismatch never merges");
        check(me.find("identity") != std::string::npos, "B4 cvec mismatch reason");
        fs::remove_all(d);
    }
    // B4 branch LRU/cap: the oldest non-default branch is pruned; the default survives and restores.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 220, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e, {}, delta::StatePolicy::exact, nullptr, false), e);
        auto f = s.find(1);
        delta::StoreProvenance p = prov_from(*f);
        SavedConversation b1 = make_image(model, 10, 220, {4});
        mutate_after(b1, 4, 500);
        ConversationSpillV2::PutResult r1;
        check(put(s, b1, id, &p, e, {}, delta::StatePolicy::exact, &r1, true), e);
        auto f1 = s.find(1);
        delta::StoreProvenance p1 = prov_from(*f1);
        SavedConversation b2 = make_image(model, 12, 220, {4, 6});
        mutate_after(b2, 6, 900);
        ConversationSpillV2::PutResult r2;
        check(put(s, b2, id, &p1, e, {}, delta::StatePolicy::exact, &r2, true), e);
        auto f2 = s.find(1);
        check(f2 && f2->branches.size() == 3, "B4 three branches before prune");
        check(s.prune_branches(1, 2, e), e);
        auto f3 = s.find(1);
        check(f3 && f3->branches.size() == 2, "B4 prune keeps the branch cap");
        check(f3->default_branch == r2.branch, "B4 prune keeps the default");
        SavedConversation out;
        check(s.take_serial(1, id, {}, out, e), e);
        check(out.live.ids == b2.live.ids, "B4 pruned store default restores");
        fs::remove_all(d);
    }
    // B0.7 P1-1: automatic park must not adopt a store by token prefix.  No live_store provenance means a
    // new base, even when the tokens (or image.store carried by mistake) match an existing store.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a = make_image(model, 8, 300);            // ids 1000..1007
        delta::StoreIdentity ida = identity_for(a);
        ConversationSpillV2 s;
        check(s.open(root, cap, ida, e), e);
        check(put(s, a, ida, nullptr, e, {}, delta::StatePolicy::exact, nullptr, false, false, false), e);
        check_eq(s.size(), 1, "B0.7 first conversation base");
        auto fa = s.find(1);
        check(fa.has_value(), "B0.7 first store present");
        const uint64_t a_bytes = fa->bytes;
        const uint64_t a_head = fa->head_tokens;
        // A different conversation with identical first N tokens, no provenance: new base, no append.
        SavedConversation b = make_image(model, 8, 301);            // same ids, different K/V
        delta::StoreIdentity idb = identity_for(b);
        ConversationSpillV2::PutResult bpr;
        check(put(s, b, idb, nullptr, e, {}, delta::StatePolicy::exact, &bpr, false, false, false), e);
        check_eq(s.size(), 2, "B0.7 prefix-only conversation gets a new base");
        check_eq(bpr.serial, 2, "B0.7 new base serial");
        check(bpr.kind == delta::AppendKind::base, "B0.7 new base kind");
        check_eq(s.find(1)->head_tokens, a_head, "B0.7 first store head untouched");
        check_eq(s.find(1)->bytes, a_bytes, "B0.7 first store bytes untouched");
        // A stale image.store naming the first store must not adopt it when the engine says no.
        SavedConversation b_stale = b;
        b_stale.store = fa->provenance;
        ConversationSpillV2::PutResult stale_pr;
        check(put(s, b_stale, idb, nullptr, e, {}, delta::StatePolicy::exact, &stale_pr, false, false, false), e);
        check(stale_pr.kind == delta::AppendKind::base, "B0.7 use_image_store=false still bases");
        check_eq(s.size(), 3, "B0.7 stale image.store is not adopted");
        // The same conversation with its provenance appends to its own store.
        SavedConversation b2 = make_image(model, 10, 301);
        delta::StoreProvenance bp;
        bp.store_id = bpr.store_id;
        bp.base_image_id = bpr.commit_id;
        bp.head_tokens = bpr.head_tokens;
        bp.head_kv_chain_id = bpr.kv_chain_id;
        bp.first_dirty = bpr.head_tokens;
        bp.chain = bpr.chain;
        b2.store = bp;
        ConversationSpillV2::PutResult b2pr;
        check(put(s, b2, idb, &bp, e, {}, delta::StatePolicy::exact, &b2pr, false, false, false), e);
        check_eq(b2pr.serial, bpr.serial, "B0.7 same conversation appends its own store");
        check_eq(b2pr.head_tokens, 10, "B0.7 same conversation head");
        check_eq(s.find(1)->head_tokens, a_head, "B0.7 first store still untouched after append");
        // A different conversation whose ids share the first N and then diverge: still a base.
        SavedConversation c = make_image(model, 10, 302);
        mutate_after(c, 4, 7000);
        delta::StoreIdentity idc = identity_for(c);
        ConversationSpillV2::PutResult cpr;
        check(put(s, c, idc, nullptr, e, {}, delta::StatePolicy::exact, &cpr, true, false, false), e);
        check(cpr.kind == delta::AppendKind::base, "B0.7 divergent different conversation bases");
        check_eq(cpr.serial, 4, "B0.7 divergent base serial");
        // A provenance naming a store that no longer exists also bases; it never falls back to a prefix.
        SavedConversation vanished = make_image(model, 9, 301);
        delta::StoreProvenance stale = bp;
        stale.store_id = {0xDEAD, 0xBEEF};
        ConversationSpillV2::PutResult vpr;
        check(put(s, vanished, idb, &stale, e, {}, delta::StatePolicy::exact, &vpr, false, false, false), e);
        check(vpr.kind == delta::AppendKind::base, "B0.7 vanished store bases");
        check_eq(vpr.serial, 5, "B0.7 vanished store new base serial");
        fs::remove_all(d);
    }
    // B0.8: A/B/A switching trusts each incoming conversation's own full-head store; a checkpoint or
    // fresh/no-store restore does not become an append authority.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a = make_image(model, 8, 400, {4});
        SavedConversation b = make_image(model, 8, 401);       // same ids, different K/V
        delta::StoreIdentity ida = identity_for(a);
        delta::StoreIdentity idb = identity_for(b);
        ConversationSpillV2 s;
        check(s.open(root, cap, ida, e), e);
        check(put(s, a, ida, nullptr, e, {}, delta::StatePolicy::exact, nullptr, false, false, false), e);
        check(put(s, b, idb, nullptr, e, {}, delta::StatePolicy::exact, nullptr, false, false, false), e);
        auto ea = s.find(1);
        auto eb = s.find(2);
        check(ea && eb, "B0.8 A/B bases");
        SavedConversation ra, rb;
        delta::RestorePlan pa, pb;
        check(s.take_serial(1, ida, {}, ra, e, nullptr, 0, {}, 0, &pa), e);
        check(s.take_serial(2, idb, {}, rb, e, nullptr, 0, {}, 0, &pb), e);
        check(ConversationSpillV2::incoming_trusts_store(ra, *ea), "B0.8 A full-head restore trusts A");
        check(ConversationSpillV2::incoming_trusts_store(rb, *eb), "B0.8 B full-head restore trusts B");
        SavedConversation ra4;
        delta::RestorePlan pa4;
        check(s.take_serial(1, ida, {}, ra4, e, nullptr, 4, {}, 0, &pa4), e);
        check(!ConversationSpillV2::incoming_trusts_store(ra4, *ea),
              "B0.8 checkpoint restore is not a full-head trust");
        SavedConversation empty;
        check(!ConversationSpillV2::incoming_trusts_store(empty, *ea), "B0.8 no-store is not trusted");
        // A after B: take A's full head again, but the prompt read consumed the retained K/V (the 96k
        // direct-spill case).  A trusted full-head live_store still attaches; park appends A's serial.
        SavedConversation a2 = make_image(model, 10, 400, {4, 8});
        delta::StoreProvenance aa;
        bool auth = false;
        check(ConversationSpillV2::attach_live_store(ra.store, true, a2.live.ids.size(), false, 0, aa, &auth),
              "B5 empty-reuse live_store attaches");
        check(auth, "B5 empty-reuse has append authority");
        check_eq(aa.head_tokens, 8, "B5 attach keeps the full head");
        delta::StoreProvenance partial;
        check(ConversationSpillV2::attach_live_store(ra.store, true, a2.live.ids.size(), true, 4, partial, &auth),
              "B5 partial reuse attaches for exact check");
        check(auth && partial.first_dirty == 4, "B5 partial reuse lowers first_dirty");
        delta::StoreProvenance no_attach;
        check(ConversationSpillV2::attach_live_store(ra.store, false, a2.live.ids.size(), false, 0, no_attach, &auth),
              "B5 untrusted live_store attaches as replay marker");
        check(!auth && no_attach.first_dirty == 0, "B5 untrusted attach has no append authority");
        check(!ConversationSpillV2::attach_live_store(ra.store, true, 4, false, 0, no_attach, &auth),
              "B5 head beyond live tokens does not attach");
        ConversationSpillV2::PutResult ar;
        check(put(s, a2, ida, &aa, e, {}, delta::StatePolicy::exact, &ar, false, false, false), e);
        check_eq(ar.serial, 1, "B0.8 A after B appends A's serial");
        check_eq(ar.head_tokens, 10, "B0.8 A after B head");
        // B after A: same for B; no store mixing.
        SavedConversation b2 = make_image(model, 10, 401, {4, 8});
        delta::StoreProvenance ba;
        check(ConversationSpillV2::attach_live_store(rb.store, true, b2.live.ids.size(), false, 0, ba),
              "B5 B empty-reuse live_store attaches");
        ConversationSpillV2::PutResult br;
        check(put(s, b2, idb, &ba, e, {}, delta::StatePolicy::exact, &br, false, false, false), e);
        check_eq(br.serial, 2, "B0.8 B after A appends B's serial");
        check_eq(br.head_tokens, 10, "B0.8 B after A head");
        check_eq(s.find(1)->head_tokens, 10, "B0.8 A store head");
        check_eq(s.find(2)->head_tokens, 10, "B0.8 B store head");
        // Fresh C no restore store: base, no prefix candidate.
        SavedConversation c = make_image(model, 8, 402);
        ConversationSpillV2::PutResult cr;
        check(put(s, c, identity_for(c), nullptr, e, {}, delta::StatePolicy::exact, &cr, false, false, false), e);
        check(cr.kind == delta::AppendKind::base && cr.serial == 3, "B0.8 fresh C bases");
        fs::remove_all(d);
    }
    // B5 96k direct-spill mock: A base -> B base -> A full-head restore (reuse consumed by the prompt) -> A
    // append serial 1 -> B restore/append serial 2.  Same token ids, different K/V; no prefix fallback.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a = make_image(model, 96089, 500, {96062});
        SavedConversation b = make_image(model, 98137, 501);
        delta::StoreIdentity ida = identity_for(a);
        delta::StoreIdentity idb = identity_for(b);
        ConversationSpillV2 s;
        check(s.open(root, cap, ida, e), e);
        ConversationSpillV2::PutResult ab, bb;
        check(put(s, a, ida, nullptr, e, {}, delta::StatePolicy::exact, &ab, false, false, false), e);
        check(put(s, b, idb, nullptr, e, {}, delta::StatePolicy::exact, &bb, false, false, false), e);
        check_eq(ab.serial, 1, "B5 96k A base serial");
        check_eq(bb.serial, 2, "B5 96k B base serial");
        auto ea = s.find(1);
        auto eb = s.find(2);
        check(ea && eb, "B5 96k stores");
        SavedConversation ra, rb;
        check(s.take_serial(1, ida, {}, ra, e), e);
        check(s.take_serial(2, idb, {}, rb, e), e);
        // Mimic the engine's real order: move live.ids/imgs out first, then decide trust with the
        // pre-move token count.  The old no-count call would see an empty image and refuse trust.
        const uint64_t ta = ra.live.ids.size(), tb = rb.live.ids.size();
        std::vector<int32_t> a_ids = std::move(ra.live.ids);
        std::vector<ConversationImageKey> a_imgs = std::move(ra.live.imgs);
        std::vector<int32_t> b_ids = std::move(rb.live.ids);
        std::vector<ConversationImageKey> b_imgs = std::move(rb.live.imgs);
        check(ra.live.ids.empty() && rb.live.ids.empty(), "B5 move-order images empty");
        check_eq(a_ids.size(), ta, "B5 A moved live count");
        check_eq(b_ids.size(), tb, "B5 B moved live count");
        (void) a_imgs; (void) b_imgs;
        check(!ConversationSpillV2::incoming_trusts_store(ra, *ea),
              "B5 move-order: moved image alone cannot establish trust");
        check(!ConversationSpillV2::incoming_trusts_store(rb, *eb),
              "B5 move-order: moved B image alone cannot establish trust");
        check(ConversationSpillV2::incoming_trusts_store(ra, *ea, {}, ta),
              "B5 move-order: A pre-move token count trusts");
        check(ConversationSpillV2::incoming_trusts_store(rb, *eb, {}, tb),
              "B5 move-order: B pre-move token count trusts");
        // The prompt read consumes the retained K/V; the live_store still attaches (empty reuse).
        delta::StoreProvenance ap, bp, part;
        check(ConversationSpillV2::attach_live_store(ra.store, true, ta, false, 0, ap),
              "B5 96k A empty-reuse attach");
        check(ConversationSpillV2::attach_live_store(rb.store, true, tb, false, 0, bp),
              "B5 96k B empty-reuse attach");
        check(ConversationSpillV2::attach_live_store(ra.store, true, ta, true, (int64_t) ta - 100, part),
              "B5 96k A partial-reuse attach");
        check_eq(part.first_dirty, ta - 100, "B5 96k A partial first_dirty");
        SavedConversation a2 = make_image(model, 96135, 500, {96062});
        SavedConversation b2 = make_image(model, 98183, 501);
        ConversationSpillV2::PutResult ar, br;
        check(put(s, a2, ida, &ap, e, {}, delta::StatePolicy::exact, &ar, false, false, false), e);
        check_eq(ar.serial, 1, "B5 96k A after B appends serial 1");
        check(put(s, b2, idb, &bp, e, {}, delta::StatePolicy::exact, &br, false, false, false), e);
        check_eq(br.serial, 2, "B5 96k B after A appends serial 2");
        check_eq(s.find(1)->head_tokens, 96135, "B5 96k A head");
        check_eq(s.find(2)->head_tokens, 98183, "B5 96k B head");
        // B5 replay below head: restore A at checkpoint 96062 (< head 96135).  Park must skip, not
        // write a duplicate base.  The engine's image carries store_trusted=false; no put happens.
        SavedConversation replay;
        delta::RestorePlan rplan;
        check(s.take_serial(1, ida, {}, replay, e, nullptr, 96062, {}, 0, &rplan), e);
        check_eq(replay.live.ids.size(), 96062, "B5 replay checkpoint tokens");
        auto er = s.find(1);
        check(er.has_value(), "B5 replay store present");
        check(!ConversationSpillV2::incoming_trusts_store(replay, *er),
              "B5 replay below head has no full-head trust");
        delta::StoreProvenance rmark;
        bool rauth = true;
        check(ConversationSpillV2::attach_live_store(replay.store, false, replay.live.ids.size(), false, 0,
                                                     rmark, &rauth),
              "B5 replay attaches as a skip marker");
        check(!rauth && rmark.first_dirty == 0, "B5 replay has no append authority");
        const size_t replay_entries = s.size();
        const uint64_t replay_bytes = er->bytes;
        const uint64_t replay_head = er->head_tokens;
        // (the engine's spill_ready returns false here; no manager put, no base)
        check_eq(s.size(), replay_entries, "B5 replay wrote no new base");
        check_eq(s.find(1)->bytes, replay_bytes, "B5 replay old bytes unchanged");
        check_eq(s.find(1)->head_tokens, replay_head, "B5 replay old head unchanged");
        // Next full-head restore still appends serial 1.
        SavedConversation ra2;
        check(s.take_serial(1, ida, {}, ra2, e), e);
        delta::StoreProvenance ap2;
        bool auth2 = false;
        check(ConversationSpillV2::attach_live_store(ra2.store, true, ra2.live.ids.size(), false, 0,
                                                     ap2, &auth2),
              "B5 full head after replay attaches");
        check(auth2, "B5 full head after replay has authority");
        SavedConversation a3 = make_image(model, 96138, 500, {96062, 96135});
        ConversationSpillV2::PutResult ar3;
        check(put(s, a3, ida, &ap2, e, {}, delta::StatePolicy::exact, &ar3, false, false, false), e);
        check_eq(ar3.serial, 1, "B5 full head after replay appends serial 1");
        check_eq(ar3.head_tokens, 96138, "B5 full head after replay head");
        // Fresh C with no store still bases; no prefix adoption.
        SavedConversation c = make_image(model, 96089, 502);
        ConversationSpillV2::PutResult cr;
        check(put(s, c, identity_for(c), nullptr, e, {}, delta::StatePolicy::exact, &cr, false, false, false), e);
        check(cr.kind == delta::AppendKind::base, "B5 fresh C bases");
        check_eq(cr.serial, 3, "B5 fresh C serial");
        fs::remove_all(d);
    }
    // Clear during a base put: the allocated store/entry cannot survive clear.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 110, {4});
        delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        std::atomic<bool> started{false}, release{false};
        std::atomic<int> put_rc{-1};
        delta::AppendOptions opt;
        opt.fault = [&](const char* step) -> int {
            if (std::string(step) == "payload_done") {
                started.store(true);
                while (!release.load()) ::usleep(1000);
            }
            return 0;
        };
        std::thread writer([&] { put_rc.store(put(s, base, id, nullptr, e, opt) ? 1 : 0); });
        for (int i = 0; i < 5000 && !started.load(); ++i) ::usleep(1000);
        check(started.load(), "clear writer reached payload");
        s.clear();
        release.store(true);
        writer.join();
        check_eq(s.size(), 0, "clear during base put leaves no entry");
        s.close();
        ConversationSpillV2 sr;
        size_t adopted = 0;
        check(sr.open(root, cap, id, e, nullptr, &adopted), e);
        check_eq(adopted, 0, "restart after clear sees no base");
        fs::remove_all(d);
    }
    // Foreign store: preserved, counted, non-evictable; disk_bytes split.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation foreign_img = make_image(model, 8, 20, {4});
        delta::StoreIdentity own_id = identity_for(foreign_img);
        delta::StoreIdentity foreign_id = identity_for(foreign_img, 0x12345678, 0xFEEDFACE);
        // Create the foreign store directly in the same fp folder.
        fs::path fp = root / spill_detail::persist_name(own_id.files.model);
        fs::create_directories(fp);
        const fs::path fpath = fp / "conv-1";
        std::vector<SessionKvSource> src;
        check(delta::store_image_sources(foreign_img, src, e), e);
        delta::AppendInput fin;
        fin.meta = &foreign_img; fin.kv = &src; fin.live_tokens = 8; fin.include_state = true;
        delta::AppendResult far;
        check(delta::store_append(fpath.string(), foreign_id, fin, {}, far, e), e);
        ConversationSpillV2 s;
        check(s.open(root, cap, own_id, e), e);
        check_eq(s.size(), 0, "foreign store is not listed");
        check_eq(s.foreign_size(), 1, "foreign store preserved");
        check(s.foreign_bytes() > 0, "foreign bytes counted");
        uint64_t own = 0, foreign = 0;
        uint64_t total = ConversationSpillV2::disk_bytes_split(root, own_id, own_id.files.model, own, foreign);
        check(total > 0 && foreign > 0, "disk_bytes_split foreign");
        SavedConversation own_img = make_image(model, 6, 21);
        check(put(s, own_img, own_id, nullptr, e), e);
        check_eq(s.foreign_size(), 1, "own put does not evict foreign");
        fs::remove_all(d);
    }


    // Sidecar store_id mismatch is quarantined separately; the store is kept and the sidecar rebuilt.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 30, {4});
        delta::StoreIdentity id = identity_for(base);
        fs::path sidecar;
        {
            ConversationSpillV2 s;
            check(s.open(root, cap, id, e), e);
            check(put(s, base, id, nullptr, e), e);
            auto f = s.find(1);
            sidecar = f->sidecar;
            delta::SidecarV2 sc;
            check(s.read_sidecar(sidecar, sc, e), e);
            sc.store_id = {0xBAD, 0xBEEF};
            check(delta::sidecar_write(sidecar.string(), sc, e), e);
        }
        {
            ConversationSpillV2 s;
            size_t adopted = 0;
            const bool ok = s.open(root, cap, id, e, nullptr, &adopted);
            check(ok, e);
            check_eq(adopted, 1, "mismatched sidecar does not hide the store");
            delta::SidecarV2 sc;
            check(s.read_sidecar(sidecar, sc, e), e);
            check(sc.store_id == s.find(1)->store_id, "sidecar rebuilt with the store_id");
        }
        fs::remove_all(d);
    }

    // v1/v2 serial conflict: the v2 store gets a fresh serial; no overlap; both remain usable.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        const SessionFileIdentity sid{0x12345678, 0xABCDEF};
        SavedConversation v1img = make_image(model, 5, 31, {2});
        {
            ConversationSpill v1;
            check(v1.open(root, cap, e, nullptr, &sid), e);
            check(v1.put(v1img, sid, e), e);
        }
        const fs::path fp = root / spill_detail::persist_name(sid.model);
        SavedConversation v2img = make_image(model, 8, 32, {4});
        mutate_after(v2img, 0, 7000);
        delta::StoreIdentity v2id = identity_for(v2img);
        std::vector<SessionKvSource> src;
        check(delta::store_image_sources(v2img, src, e), e);
        delta::AppendInput in;
        in.meta = &v2img; in.kv = &src; in.live_tokens = 8; in.include_state = true;
        delta::AppendResult ar;
        const bool sa = delta::store_append((fp / "conv-1").string(), v2id, in, {}, ar, e);
        check(sa, e);
        ConversationSpillV2 s;
        size_t adopted = 0;
        const bool sok = s.open(root, cap, v2id, e, nullptr, &adopted);
        check(sok, e);
        check_eq(adopted, 2, "v1 and v2 both adopted");
        check(s.find(1) && s.find(1)->kind == ConversationSpillV2::Kind::v1, "serial 1 stays v1");
        check(s.find(2) && s.find(2)->kind == ConversationSpillV2::Kind::v2, "conflicting v2 renamed to 2");
        check(fs::exists(fp / "conv-2.strata-v2") && fs::exists(fp / "conv-2.meta"), "renamed store/sidecar");
        SavedConversation out;
        check(take(s, 2, v2id, out, e), e);
        check(out.live.ids == v2img.live.ids, "renamed v2 take");
        s.close();
        ConversationSpillV2 s2;
        check(s2.open(root, cap, v2id, e), e);
        check_eq(s2.size(), 2, "restart keeps v1 and renamed v2");
        check(s2.find(1) && s2.find(1)->kind == ConversationSpillV2::Kind::v1, "restart keeps v1 entry");
        check(s2.find(2) && s2.find(2)->kind == ConversationSpillV2::Kind::v2, "restart keeps v2 entry");
        SavedConversation v1out;
        check(take(s2, 1, v2id, v1out, e), e);
        check(v1out.live.ids == v1img.live.ids, "restart v1 entry take");
        fs::remove_all(d);
    }

    // LRU/cap and foreign non-evictable headroom.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a = make_image(model, 8, 40, {4});
        SavedConversation b = make_image(model, 8, 41, {4});
        SavedConversation c = make_image(model, 8, 42, {4});
        mutate_after(b, 0, 1000);
        mutate_after(c, 0, 2000);
        delta::StoreIdentity id = identity_for(a);
        const uint64_t small_cap = 100ull << 10;
        {
            ConversationSpillV2 s;
            check(s.open(root, small_cap, id, e), e);
            check(put(s, a, id, nullptr, e), e);
            check(put(s, b, id, nullptr, e), e);
            check(put(s, c, id, nullptr, e), e);
            check(s.size() <= 2 && s.budget().used <= small_cap, "LRU keeps the tier under the cap");
        }
        fs::remove_all(d);
    }
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation foreign_img = make_image(model, 8, 50, {4});
        delta::StoreIdentity own_id = identity_for(foreign_img);
        delta::StoreIdentity foreign_id = identity_for(foreign_img, 0x12345678, 0xFEEDFACE);
        const fs::path fp = root / spill_detail::persist_name(own_id.files.model);
        fs::create_directories(fp);
        const fs::path fpath = fp / "conv-1";
        std::vector<SessionKvSource> src;
        check(delta::store_image_sources(foreign_img, src, e), e);
        delta::AppendInput fin;
        fin.meta = &foreign_img; fin.kv = &src; fin.live_tokens = 8; fin.include_state = true;
        delta::AppendResult far;
        check(delta::store_append((fp / "conv-1").string(), foreign_id, fin, {}, far, e), e);
        ConversationSpillV2 s;
        check(s.open(root, 220ull << 10, own_id, e), e);
        check_eq(s.size(), 0, "foreign store not an entry");
        check_eq(s.foreign_size(), 1, "foreign store preserved");
        check(s.foreign_bytes() > 0, "foreign bytes counted");
        delta::StoreProbe fprobe;
        std::string pe;
        check(delta::store_probe(fpath.string(), fprobe, pe), pe);
        check(fprobe.exists && !fprobe.corrupt && !fprobe.store_id.zero(),
              "P0-A foreign store is structurally valid");
        delta::OpenResult foreign_open;
        delta::StoreStatus foreign_status;
        check(!delta::store_open(fpath.string(), own_id, false, {}, foreign_open, pe, &foreign_status),
              "P0-A identity probe/open separates foreign from corrupt");
        check(foreign_status.foreign_identity && !foreign_status.corrupt, "P0-A foreign status");
        uint64_t total = ConversationSpillV2::disk_bytes(root, own_id.files.model);
        uint64_t down = 0, fdown = 0;
        ConversationSpillV2::disk_bytes_split(root, own_id, own_id.files.model, down, fdown);
        check(total > 0 && fdown > 0 && total >= down + fdown, "B-U12 disk_bytes own/foreign split");
        for (int i = 0; i < 4; ++i) {
            SavedConversation img = make_image(model, 8, 60 + i, {4});
            mutate_after(img, 0, 100 * (i + 1));
            check(put(s, img, own_id, nullptr, e), e);
        }
        check_eq(s.foreign_size(), 1, "foreign store never evicted");
        check(s.foreign_bytes() <= s.budget().cap, "foreign bytes are headroom");
        s.clear();
        check_eq(s.size(), 0, "clear drops own entries");
        check_eq(s.foreign_size(), 1, "clear preserves foreign stores");
        fs::remove_all(d);
    }


    // Sidecar fault: a directory at the sidecar name cannot be written; adopt quarantines it and rebuilds.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 80, {4});
        delta::StoreIdentity id = identity_for(base);
        const fs::path fp = root / spill_detail::persist_name(id.files.model);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(put(s, base, id, nullptr, e), e);
        s.close();
        fs::remove(fp / "conv-1.meta");
        fs::create_directories(fp / "conv-1.meta");
        ConversationSpillV2 s2;
        size_t adopted = 0;
        check(s2.open(root, cap, id, e, nullptr, &adopted), e);
        check_eq(adopted, 1, "sidecar fault store adopted");
        check(fs::is_regular_file(fp / "conv-1.meta"), "sidecar rebuilt after fault");
        delta::SidecarV2 sc;
        check(s2.read_sidecar(fp / "conv-1.meta", sc, e), e);
        check(!sc.store_id.zero(), "rebuilt sidecar store_id");
        fs::remove_all(d);
    }

    // Rollback rehearsal: move v2 stores out of the v1 root; the v1 cache opens and restores intact.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        const SessionFileIdentity sid{0x12345678, 0xABCDEF};
        SavedConversation v1img = make_image(model, 5, 90, {2});
        {
            ConversationSpill v1;
            check(v1.open(root, cap, e, nullptr, &sid), e);
            check(v1.put(v1img, sid, e), e);
        }
        SavedConversation v2img = make_image(model, 8, 91, {4});
        delta::StoreIdentity v2id = identity_for(v2img);
        {
            ConversationSpillV2 s;
            check(s.open(root, cap, v2id, e), e);
            check(put(s, v2img, v2id, nullptr, e), e);
        }
        const fs::path fp = root / spill_detail::persist_name(sid.model);
        const fs::path quarantine = root / "quarantine";
        fs::create_directories(quarantine);
        for (const auto& ent : fs::directory_iterator(fp)) {
            const std::string n = ent.path().filename().string();
            if (n.find(".strata-v2") != std::string::npos || n == "conv-2.meta")
                fs::rename(ent.path(), quarantine / n);
        }
        ConversationSpill v1;
        size_t adopted = 0;
        check(v1.open(root, cap, e, nullptr, &sid, &adopted), e);
        check_eq(adopted, 1, "rollback: v1 cache adopted");
        auto m = v1.best(v1img.live.ids, {}, true);
        SavedConversation out;
        check(m.serial && v1.take_serial(m.serial, sid, {}, out, e), e);
        check(out.live.ids == v1img.live.ids, "rollback: v1 take after v2 removed");
        fs::remove_all(d);
    }
    // Unknown artifacts are preserved; invalid v1 pairs delete only their pair.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 6, 70, {4});
        delta::StoreIdentity id = identity_for(base);
        const fs::path fp = root / spill_detail::persist_name(id.files.model);
        fs::create_directories(fp);
        std::ofstream(fp / "notes.txt") << "keep";
        std::ofstream(fp / "conv-9.meta") << "SPM1bad";
        std::ofstream(fp / "conv-9.session") << "bad";
        std::ofstream(fp / "conv-8.session") << "orphan";
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        check(fs::exists(fp / "notes.txt"), "unknown file preserved");
        check(!fs::exists(fp / "conv-9.meta") && !fs::exists(fp / "conv-9.session"), "invalid v1 pair deleted");
        check(!fs::exists(fp / "conv-8.session"), "v1 orphan session removed");
        check(put(s, base, id, nullptr, e), e);
        fs::remove_all(d);
    }
    // C2 P2: put_streamed (live SessionKvSource, no host K/V image) writes the same head/delta as put, and a
    // streamed capture with an empty meta.kv is refused by nothing but the source contract.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation base = make_image(model, 8, 81, {4});
        const delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        delta::AppendOptions ao;
        ConversationSpillV2::PutResult a, b;
        check(put(s, base, id, nullptr, e, ao, delta::StatePolicy::exact, &a, false, false, false), e);
        SavedConversation meta = base;
        meta.kv.clear();
        std::vector<SessionKvSource> sources;
        check(delta::store_image_sources(base, sources, e), e);
        check(s.put_streamed(meta, sources, id, nullptr, e, ao, delta::StatePolicy::exact, &b, false, false, false), e);
        check_eq(a.head_tokens, b.head_tokens, "C2 put_streamed: same head tokens");
        check_eq(a.kv_bytes, b.kv_bytes, "C2 put_streamed: same K/V delta bytes");
        check_eq(a.state_bytes, b.state_bytes, "C2 put_streamed: same state bytes");
        SavedConversation full, streamed;
        check(take(s, a.serial, id, full, e), e);
        check(take(s, b.serial, id, streamed, e), e);
        check(full.live.ids == streamed.live.ids, "C2 put_streamed: restored ids");
        check(full.live.gdn == streamed.live.gdn && full.live.ple == streamed.live.ple &&
              full.live.tails == streamed.live.tails && full.live.dead == streamed.live.dead &&
              full.live.block_pos == streamed.live.block_pos, "C2 put_streamed: restored state");
        check_eq(full.kv.size(), streamed.kv.size(), "C2 put_streamed: restored layers");
        for (size_t i = 0; i < full.kv.size(); ++i)
            check(full.kv[i].k == streamed.kv[i].k && full.kv[i].v == streamed.kv[i].v &&
                  full.kv[i].k_scale == streamed.kv[i].k_scale && full.kv[i].v_scale == streamed.kv[i].v_scale &&
                  full.kv[i].pooled == streamed.kv[i].pooled, "C2 put_streamed: restored K/V bytes");
        // The streamed contract refuses a meta that still carries a host image.
        check(!s.put_streamed(base, sources, id, nullptr, e, ao, delta::StatePolicy::exact, nullptr, false, false, false),
              "C2 put_streamed: refuses meta.kv");
        // A streamed append writes only the delta pages and reaches the new head.
        SavedConversation next = make_image(model, 12, 81, {4});
        SavedConversation next_meta = next;
        next_meta.kv.clear();
        std::vector<SessionKvSource> next_sources;
        check(delta::store_image_sources(next, next_sources, e), e);
        const auto ent = s.find(b.serial);
        check(ent.has_value(), "C2 put_streamed append: entry present");
        delta::StoreProvenance prov = prov_from(*ent);
        ConversationSpillV2::PutResult app;
        check(s.put_streamed(next_meta, next_sources, id, &prov, e, ao, delta::StatePolicy::exact, &app, false, false, false),
              e);
        check_eq(app.head_tokens, 12, "C2 put_streamed append: new head");
        check(app.kv_bytes > 0, "C2 put_streamed append: delta K/V written");
        SavedConversation after;
        check(take(s, b.serial, id, after, e), e);
        check(after.live.ids == next.live.ids, "C2 put_streamed append: restored new ids");
        fs::remove_all(d);
    }

    // C2 P1: a pinned entry is never the LRU victim.  With the tier at its cap and every entry pinned, a put is
    // refused (old heads stay); after unpinning one, the unpinned entry goes instead of the pinned one.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation a_img = make_image(model, 6, 91, {});
        SavedConversation b_img = make_image(model, 7, 92, {});
        SavedConversation c_img = make_image(model, 5, 93, {});
        const delta::StoreIdentity id = identity_for(a_img);
        ConversationSpillV2::PutResult pa, pb;
        uint64_t used = 0;
        {
            ConversationSpillV2 s;
            check(s.open(root, UINT64_MAX, id, e), e);
            check(put(s, a_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pa, false, false, false), e);
            check(put(s, b_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pb, false, false, false), e);
            used = s.bytes();
        }
        ConversationSpillV2 s;
        size_t adopted = 0;
        // A little headroom: adopt recomputes e.bytes including the sidecar written after the first put's own
        // accounting, so an exact-cap reopen would drop one entry for a few hundred bytes.
        check(s.open(root, used + (64u << 10), id, e, nullptr, &adopted), e);
        check_eq(adopted, 2, "C2 pin: two entries adopted just under the cap");
        check(s.find(pa.serial).has_value() && s.find(pb.serial).has_value(), "C2 pin: both entries present");
        s.pin_serial(pa.serial);
        s.pin_serial(pb.serial);
        check(s.is_pinned(pa.serial) && s.is_pinned(pb.serial), "C2 pin: both pinned");
        ConversationSpillV2::PutResult pc;
        check(!put(s, c_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pc, false, false, false),
              "C2 pin: a full cap with every entry pinned refuses the put");
        check(s.find(pa.serial).has_value() && s.find(pb.serial).has_value(), "C2 pin: pinned entries survive the refusal");
        s.unpin_serial(pb.serial);
        check(put(s, c_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pc, false, false, false),
              "C2 pin: after unpinning one, the put fits");
        check(s.find(pa.serial).has_value(), "C2 pin: the still-pinned entry survived the eviction");
        check(!s.find(pb.serial).has_value(), "C2 pin: the unpinned entry was the victim");
        SavedConversation survived;
        check(take(s, pa.serial, id, survived, e), e);
        check(survived.live.ids == a_img.live.ids, "C2 pin: the pinned entry still restores after the eviction");
        fs::remove_all(d);
    }

    // C2 P1 regression: an unchosen candidate must not be pinned (a leaked pin would make the outgoing park's
    // cap eviction fail), and a serial park failure is not fatal even with no pending candidate.
    {
        check(!ConversationSpillV2::serial_pin_selected(true, 7, 5, 10), "C2 pin select: shorter candidate is not selected");
        check(ConversationSpillV2::serial_pin_selected(true, 7, 11, 10), "C2 pin select: longer candidate is selected");
        check(!ConversationSpillV2::serial_pin_selected(false, 7, 11, 10), "C2 pin select: non-serial never pins");
        check(!ConversationSpillV2::serial_park_failure_fatal(true), "C2 park fail: serial failure is a soft skip");
        check(ConversationSpillV2::serial_park_failure_fatal(false), "C2 park fail: non-serial failure stays ERR");
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        // B is large enough that evicting it is what makes room for the next park; C stands in for an entry the
        // engine deliberately keeps.  If B (an unselected SSD candidate) were left pinned, the put below would fail.
        SavedConversation a_img = make_image(model, 5, 121, {});
        SavedConversation b_img = make_image(model, 2048, 122, {});
        SavedConversation c_img = make_image(model, 5, 123, {});
        const delta::StoreIdentity id = identity_for(a_img);
        ConversationSpillV2::PutResult pa, pb, pc;
        uint64_t used = 0;
        {
            ConversationSpillV2 s;
            check(s.open(root, UINT64_MAX, id, e), e);
            check(put(s, b_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pb, false, false, false), e);
            check(put(s, c_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pc, false, false, false), e);
            used = s.bytes();
        }
        ConversationSpillV2 s;
        size_t adopted = 0;
        check(s.open(root, used + (64u << 10) - 1, id, e, nullptr, &adopted), e);
        s.pin_serial(pc.serial);   // (the deliberately kept entry)
        // The selection helper says no for this candidate: no pin, so the next put may still evict it.
        check(!ConversationSpillV2::serial_pin_selected(true, pb.serial, 3, 7), "C2 pin leak: unselected candidate stays unpinned");
        check(!s.is_pinned(pb.serial), "C2 pin leak: manager holds no pin for the unselected entry");
        check(put(s, a_img, id, nullptr, e, {}, delta::StatePolicy::exact, &pa, false, false, false),
              "C2 pin leak: an unselected entry does not block the next put");
        check(s.find(pc.serial).has_value(), "C2 pin leak: the deliberately pinned entry survives");
        check(!s.find(pb.serial).has_value(), "C2 pin leak: the unselected entry was the victim");
        fs::remove_all(d);
    }
    // C2 regression: v1 takes emit no RestorePlan; the deferred take must use the image's live prefix or the
    // candidate is discarded as 0 tokens.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation v1img = make_image(model, 5, 131, {2});
        const SessionFileIdentity sid{0x12345678, 0xABCDEF};
        {
            ConversationSpill v1;
            size_t cleaned = 0, adopted = 0;
            check(v1.open(root, cap, e, &cleaned, &sid, &adopted), e);
            check(v1.put(v1img, sid, e), e);
        }
        SavedConversation base = make_image(model, 8, 132, {4});
        const delta::StoreIdentity id = identity_for(base);
        ConversationSpillV2 s;
        size_t adopted = 0;
        check(s.open(root, cap, id, e, nullptr, &adopted), e);
        auto m = s.best(v1img.live.ids, v1img.live.imgs, true);
        check(m.serial && m.live, "C2 v1 deferred: best finds the v1 live entry");
        SavedConversation out;
        delta::RestorePlan empty_plan;
        delta::StoreStatus st;
        check(s.take_serial(m.serial, id, {}, out, e, &st, m.tokens, m.branch, 0, &empty_plan), e);
        check_eq(empty_plan.restore_tokens, 0, "C2 v1 deferred: v1 take emits no plan");
        check_eq(ConversationSpillV2::serial_take_tokens(empty_plan, out), out.live.ids.size(),
                 "C2 v1 deferred: tokens fall back to the v1 image");
        check_eq(ConversationSpillV2::serial_take_tokens(empty_plan, out), 5, "C2 v1 deferred: the v1 prefix is kept");
        check(ConversationSpillV2::serial_take_live(empty_plan, m.live), "C2 v1 deferred: the v1 live flag is kept");
        check(ConversationSpillV2::serial_take_branch(empty_plan, m.branch).zero(),
              "C2 v1 deferred: v1 has no v2 branch");
        fs::remove_all(d);
    }
    // C3: the CPU half of a streamed restore: a plan and the state-only meta (lower checkpoints included) without
    // building a K/V image.  The delta test covers the page sink itself.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation img = make_image(model, 9, 95, {4});
        const delta::StoreIdentity id = identity_for(img);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        ConversationSpillV2::PutResult pr;
        check(put(s, img, id, nullptr, e, {}, delta::StatePolicy::exact, &pr, false, false, false), e);
        delta::RestorePlan plan;
        delta::StoreStatus st;
        check(s.take_serial_plan(pr.serial, id, 9, {}, plan, e, &st), e);
        check_eq(plan.restore_tokens, 9, "C3 v2: stream plan reaches the exact target");
        check(!plan.pages.empty(), "C3 v2: stream plan carries pages");
        check_eq(plan.layers.size(), img.kv.size(), "C3 v2: stream plan carries every layer");
        SavedConversation meta;
        check(s.take_serial_streamed_meta(pr.serial, id, plan, {}, meta, e, &st), e);
        check(meta.kv.empty(), "C3 v2: streamed meta has no K/V image");
        check(meta.live.ids == img.live.ids && meta.live.imgs == img.live.imgs, "C3 v2: streamed meta ids/images");
        check_eq(meta.store.head_tokens, 9, "C3 v2: streamed meta store bound");
        bool have_ckpt = false;
        for (const auto& c : meta.checkpoints)
            if (c.ids.size() == 4 && c.gdn == state_for(model, 4, 95).gdn) have_ckpt = true;
        check(have_ckpt, "C3 v2: streamed meta carries the lower checkpoint's state");
        // The full failure path generate uses: a corrupted streamed page reports corrupt, then quarantine_serial
        // moves the store aside before the request ends FATAL.
        const auto& fp = plan.pages.front();
        const fs::path seg = fs::path(delta::store_directory(
                                 (s.dir() / ("conv-" + std::to_string(pr.serial))).string())) /
                             plan.fds[fp.fd_index].name;
        {
            std::fstream f(seg, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0;
            f.seekg((std::streamoff) fp.file_offset); f.read(&c, 1);
            f.clear(); f.seekp((std::streamoff) fp.file_offset);
            c ^= 0x5a; f.write(&c, 1); f.flush();
        }
        delta::RestoreSink accept;
        accept.write = [](uint32_t, uint32_t, uint64_t, const uint8_t*, size_t) { return true; };
        accept.zero = [](uint32_t, uint32_t, uint64_t, size_t) { return true; };
        SavedConversation corrupt_meta = meta;
        delta::StoreStatus cst;
        check(!delta::store_restore_plan_streamed(plan, {}, accept, corrupt_meta, nullptr, e, &cst),
              "C3 v2: a corrupted streamed page fails");
        check(cst.corrupt, "C3 v2: the streamed failure reports corrupt");
        check(s.quarantine_serial(pr.serial, "C3 test: corrupt streamed restore"), "C3 v2: quarantine_serial moves the entry");
        check(!s.find(pr.serial).has_value(), "C3 v2: a quarantined entry is no longer offered");
        fs::remove_all(d);
    }

    // CODE-REVIEW blocker: a streamed restore must keep the store bound, so the next park appends to the same
    // serial/store (not a fresh ~12.6 GiB base).  Emulates the engine: take plan+meta, stream through delta,
    // attach the live store, then park the longer conversation with that provenance.
    {
        std::string d = mkdtemp_dir();
        const fs::path root = d;
        SavedConversation img = make_image(model, 8, 97, {4});
        const delta::StoreIdentity id = identity_for(img);
        ConversationSpillV2 s;
        check(s.open(root, cap, id, e), e);
        ConversationSpillV2::PutResult base;
        check(put(s, img, id, nullptr, e, {}, delta::StatePolicy::exact, &base, false, false, false), e);
        const auto entry = s.find(base.serial);
        check(entry.has_value(), "C3 store-bound: entry exists");
        const uint64_t bytes_before = s.bytes();
        delta::RestorePlan plan;
        delta::StoreStatus st;
        check(s.take_serial_plan(base.serial, id, 8, {}, plan, e, &st), e);
        SavedConversation meta;
        check(s.take_serial_streamed_meta(base.serial, id, plan, {}, meta, e, &st), e);
        check(!meta.store.store_id.zero() && meta.store.head_tokens == 8, "C3 store-bound: meta carries the plan store");
        delta::RestoreSink sink;
        sink.write = [](uint32_t, uint32_t, uint64_t, const uint8_t*, size_t) { return true; };
        sink.zero = [](uint32_t, uint32_t, uint64_t, size_t) { return true; };
        check(delta::store_restore_plan_streamed(plan, {}, sink, meta, nullptr, e, &st), e);
        check(meta.store.store_id == entry->store_id, "C3 store-bound: streamed restore keeps store_id");
        check(meta.store.head_tokens == 8 && meta.store.head_kv_chain_id == plan.kv_chain_id,
              "C3 store-bound: streamed restore keeps the head/kv chain");
        check(ConversationSpillV2::incoming_trusts_store(meta, *entry, plan.branch, plan.restore_tokens),
              "C3 store-bound: the streamed image trusts the store head (engine helper)");
        check_eq(s.bytes(), bytes_before, "C3 store-bound: streamed restore leaves the store bytes unchanged");
        delta::StoreProvenance live;
        bool authority = false;
        check(ConversationSpillV2::attach_live_store(meta.store, true, 8, false, 0, live, &authority) && authority,
              "C3 store-bound: the restored store has append authority");
        SavedConversation next = make_image(model, 12, 97, {4});
        ConversationSpillV2::PutResult app;
        check(put(s, next, id, &live, e, {}, delta::StatePolicy::exact, &app, false, false, false), e);
        check_eq(app.serial, base.serial, "C3 store-bound: next park appends to the same serial");
        check(app.kind == delta::AppendKind::appended, "C3 store-bound: next park is an append, not a base");
        check_eq(app.head_tokens, 12, "C3 store-bound: append reaches the new head");
        check(app.store_id == entry->store_id, "C3 store-bound: append keeps the store id");
        check_eq(s.size(), 1, "C3 store-bound: no second store was created");
        fs::remove_all(d);
    }

    std::fprintf(stderr, "B2 tests: %d checks\n", checks);
    std::fprintf(stderr, "PASS\n");
    return 0;
}
