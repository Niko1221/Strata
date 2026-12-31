// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#if defined(STRATA_Q4_LITE)
#include "strata/core/conversation_memory.hpp"
#endif
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }

// A physical ring, not a second copy of the native split representation.
// Reuse the same bounded file producer and checksum as direct session saves.
struct RingProvider {
    static constexpr uint64_t format_id = 42;
    struct Image {
        SnapshotPrefix prefix;
        bool cvec = false;
        uint8_t head = 0;
        std::vector<uint8_t> cells;
    };
    using ReadLimits = SessionReadLimits;
    using WriteOptions = SessionWriteOptions;
    static SnapshotIndex index(const Image& s) {
        SnapshotIndex i;
        i.live = s.prefix;
        return i;
    }
    static bool matches(const Image& s, const SnapshotIndex& i) { return index(s) == i; }
    static SavedConversation metadata(const Image& s) {
        SavedConversation m;
        m.cvec = s.cvec;
        m.live.ids = s.prefix.ids;
        m.live.imgs = s.prefix.imgs;
        m.live.gdn = {s.head};
        return m;
    }
    static size_t resident_bytes(const Image& s) { return s.cells.size(); }
    static uint64_t encoded_bytes(const Image& s, const WriteOptions&) {
        auto m = metadata(s);
        m.kv.emplace_back();
        return session_file_size(m) + s.cells.size();
    }
    static bool write(const std::string& file, const Image& s, const SessionFileIdentity& id,
                      size_t& n, std::string& why, const WriteOptions& opts, SessionStatus* status) {
        SessionKvSource layer;
        layer.sizes[0] = s.cells.size();
        layer.read = [&](size_t part, size_t offset, void* dst, size_t count) {
            if (part || !count || count > s.cells.size() || offset > s.cells.size() - count) return false;
            const size_t pos = (s.head + offset) % s.cells.size();
            const size_t first = std::min(count, s.cells.size() - pos);
            std::memcpy(dst, s.cells.data() + pos, first);
            std::memcpy((uint8_t*)dst + first, s.cells.data(), count - first);
            return true;
        };
        return session_file_write(file, metadata(s), {layer}, id, n, why, opts, status);
    }
    static bool read(const std::string& file, const SessionFileIdentity& id, Image& s, size_t& n,
                     std::string& why, const ReadLimits& limits, SessionStatus* status) {
        SavedConversation decoded;
        if (!session_file_read(file, id, decoded, n, why, limits, status)) return false;
        if (decoded.kv.size() != 1 || decoded.live.gdn.size() != 1) return false;
        const auto& bytes = decoded.kv[0].k;
        s.cvec = decoded.cvec;
        s.prefix = {decoded.live.ids, decoded.live.imgs};
        s.head = decoded.live.gdn[0];
        if (s.head >= bytes.size()) return false;
        s.cells.resize(bytes.size());
        const size_t first = bytes.size() - s.head;
        return bytes.read(s.cells.data() + s.head, 0, first) && bytes.read(s.cells.data(), first, s.head);
    }
};

// The two layouts share admission, a real file round trip, multi-image
// matching and the same device-acknowledgement contract.
template<class Store, class Verify>
void transfer(const fs::path& root, const typename Store::Image& input, SessionFileIdentity id,
              typename Store::Limits limits, Verify verify) {
    Store s;
    std::string why;
    uint64_t serial = 0;
    check(s.open(root, 1u << 28, why, nullptr, &id), "layout: open");
    check(s.put(input, id, why, &serial), "layout: store from slot 3");
    const auto key = s.entry(0).live;
    s.close();
    size_t adopted = 0;
    check(s.open(root, 1u << 28, why, nullptr, &id, &adopted) && adopted == 1, "layout: restart");
    auto more = key.ids;
    more.push_back(42);
    auto swapped = key.imgs;
    std::swap(swapped[0].hash, swapped[1].hash);
    const auto m = s.best(more, key.imgs, input.cvec);
    check(m.serial == serial && m.tokens == (int64_t) key.ids.size() &&
          !s.best(more, swapped, input.cvec).tokens, "layout: ordered input fragments");
    typename Store::ReadLease lease({1, 900, 2});
    typename Store::Image decoded;
    const bool ok = s.take_serial(m.serial, id, limits, decoded, why, &lease);
    if (!ok) std::fprintf(stderr, "layout: %s\n", why.c_str());
    check(ok && verify(decoded) && lease.commit({1, 900, 2}), "layout: slot 1 byte-exact restore");
}
void layouts(const fs::path& path) {
    RingProvider::Image ring;
    ring.prefix = {{11, 12, 13, 14, 15}, {{1, 18}, {3, 42}}};
    ring.head = 23;
    ring.cells.resize((16 << 20) + 17); // cross the file block and wrap
    for (size_t i = 0; i < ring.cells.size(); ++i) ring.cells[i] = (uint8_t) (i * 41 + 13);
    transfer<SnapshotStore<RingProvider>>(path, ring, {8, 99}, {}, [&](const auto& out) {
        return out.head == ring.head && out.cells == ring.cells;
    });

    SavedConversation split;
    split.geometry[1] = 3;
    split.layer_hi = 1;
    split.live.ids = ring.prefix.ids;
    split.live.imgs = ring.prefix.imgs;
    split.live.gdn = {8, 9, 10};
    auto b = split;
    b.layer_lo = 1; b.layer_hi = 3;
    b.live.gdn = {20, 21, 22};
    split.stage_images.push_back(std::move(b));
    SessionReadLimits l;
    l.stage_limits.resize(1);
    l.geometry = split.geometry;
    l.max_stages = 1;
    l.layer_range = std::make_pair(0, 1);
    l.stage_limits[0].layer_range = std::make_pair(1, 3);
    const SessionFileIdentity id{9, 81, 90, {"sm_86", "sm_86"}};
    transfer<ConversationSpill>(path, split, id, l, [&](const auto& out) {
        return out.live.gdn == split.live.gdn && out.stage_images.size() == 1 &&
               out.stage_images[0].live.gdn == split.stage_images[0].live.gdn;
    });
    // A rejected split must not spend the only LRU entry just to find out
    // that a stage was still pending or belonged to another conversation.
    ConversationSpill s;
    std::string why;
    uint64_t serial = 0;
    const auto dir = path / "split-admission";
    check(s.open(dir, 1u << 20, why, nullptr, &id) && s.put(split, id, why, &serial),
          "split admission: seed");
    const auto one = s.bytes();
    s.close();
    check(s.open(dir, one, why, nullptr, &id) && s.find(serial), "split admission: exactly full");
    split.live.ids.front() = split.stage_images.front().live.ids.front() = 17;
    const auto reject = [&](const char* label) {
        check(!s.put(split, id, why) && s.find(serial) && s.bytes() == one &&
              s.size() == 1 && !s.budget().reserved, label);
    };
    for (auto* stage : {&split, &split.stage_images.front()}) {
        stage->live_pending = std::make_shared<int>(1);
        reject("split admission: checkpoint still pending");
        stage->live_pending.reset();
        stage->pending = std::make_shared<int>(1);
        reject("split admission: KV still pending");
        stage->pending.reset();
    }
    split.live.ids.front() = 18;
    reject("split admission: stage mismatch");
    split.live.ids.front() = 17;
    check(s.put(split, id, why) && !s.find(serial) && s.size() == 1 && s.bytes() == one,
          "split admission: valid replacement can evict");
}
}  // namespace

int main() {
    {
        using Provider = ConversationStateProvider;
        SessionReadLimits limits;
        limits.admit = [](uint64_t n, std::string&) { return n <= 100; };
        std::vector<size_t> seen;
        std::string err;
        auto configure = [&](size_t i, SessionReadLimits& l) {
            seen.push_back(i);
            l.max_tokens = 10 + i;
            l.layer_range = std::make_pair(i, i + 1);
            l.max_kv_layers = 0;
            return true;
        };
        check(!Provider::plan_read(limits, 0, 64, configure) &&
              !Provider::plan_read(limits, kMaxSessionStages + 1, 64, configure) && seen.empty(),
              "invalid file stage counts do not inspect devices");
        check(Provider::plan_read(limits, 3, 64, configure) &&
              seen == std::vector<size_t>{0,1,2} && limits.max_tokens == 10 &&
              limits.stage_limits.size() == 2 && limits.stage_limits[1].max_tokens == 12 &&
              limits.draft_width == 64 && limits.admit && !limits.admit(101, err),
              "per-device limits retain root admission");
        check(Provider::plan_read(limits, 1, 64, configure) &&
              limits.stage_limits.empty() && !limits.draft_width,
              "single stage excludes split options");
        SavedConversation image;
        image.stage_images.resize(2);
        check(Provider::can_spill(image, 3, false) && !Provider::can_spill(image, 3, true) &&
              !Provider::can_spill(image, 2, false), "require complete stage and draft state");
        seen.clear();
        auto validate = [&](size_t i, const SavedConversation& s) {
            seen.push_back(i);
            return &s == (i ? &image.stage_images[i - 1] : &image);
        };
        check(!Provider::validate_stages(image, 2, validate, err) && seen.empty(),
              "wrong topology rejected before touching any device");
        check(Provider::validate_stages(image, 3, validate, err) && seen == std::vector<size_t>{1,2,0},
              "validate all secondary stages then root");
        seen.clear();
        check(!Provider::validate_stages(image, 3, [&](size_t i, const SavedConversation& s) {
            return validate(i, s) && i != 2;
        }, err) && seen == std::vector<size_t>{1,2}, "invalid stage stops restore before root");
    }
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    layouts(root / "layout-test");
    {   // restart sizing through spill_start (the start generate.cpp runs): a persistent tier's own files lower the disk's
        // free space; its next start counts them back, so a tier that filled the disk to its floor keeps every entry, and
        // the 64 MiB minimum is judged with them.  Simulated disk: free space is what the tier's files leave of `disk`.
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {tag, tag + 1};
            s.live.gdn.assign(8 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-start-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{5, 6};
        constexpr uint64_t MiB = uint64_t(1) << 20, disk = 400 * MiB;
        uint64_t others = 0;   // what other programs take of the disk
        auto on_disk = [&] {
            uint64_t b = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                if (it->is_regular_file(e2)) b += it->file_size(e2);
            return b;
        };
        auto metas = [&] {
            size_t n = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                n += it->path().extension() == ".meta";
            return n;
        };
        auto avail = [&] { return disk - on_disk() - others; };
        std::string e, why;
        // a first run fills the tier; returns what it kept
        auto fill = [&](int64_t flag, uint64_t floor, int n) {
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            const uint64_t cap = spill_start(s, sroot, avail(), flag, floor, &id, why);
            for (int i = 0; cap && i < n; ++i) s.put(img(10 * (i + 1)), id, e);
            return std::make_pair(cap, s.size());
        };
        auto restart = [&](int64_t flag, uint64_t floor, size_t* adopted, uint64_t* cap) {
            ConversationSpill s;
            size_t cleaned = 0;
            *adopted = 0;
            *cap = spill_start(s, sroot, avail(), flag, floor, &id, why, &cleaned, adopted);
            return s.enabled();
        };
        size_t adopted = 0;
        uint64_t cap = 0;
        {   // fixture D: explicit flag, the reopened cap from free space alone falls under the minimum
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            check(cap1 == 100 * MiB && kept >= 9, "start: explicit flag, first run fills the tier");
            check(spill_start_cap(avail(), 100, 290 * MiB) < kSpillMinCap, "start: from free space alone the restart is under the minimum");
            for (int run = 0; run < 3; ++run)
                check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: D, every restart keeps all and the cap");
            others = 30 * MiB;   // another program takes space: the oldest go, the floor holds
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted < kept && cap < cap1 && on_disk() + others + 290 * MiB <= disk + MiB,
                  "start: space taken by others: the oldest go, the floor holds");
            const size_t left = metas();
            others = 120 * MiB;  // genuinely under the minimum even with the tier's own files: off, nothing removed
            check(!restart(100, 290 * MiB, &adopted, &cap) && cap == 0 && metas() == left && adopted == 0,
                  "start: genuinely full: the tier stays off and keeps its files");
            others = 0;
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == left, "start: space back: the kept files are adopted");
        }
        {   // fixture F: the flag above free - floor, the tier fills to the floor
            const auto [cap1, kept] = fill(1000, 290 * MiB, 16);
            check(cap1 == 110 * MiB && kept >= 10, "start: flag above free space, first run fills to the floor");
            check(restart(1000, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: F, the restart keeps all");
        }
        {   // the automatic size (a quarter of free space), filled to its cap
            const auto [cap1, kept] = fill(-1, 0, 16);
            check(cap1 == 100 * MiB && kept >= 9, "start: default size, first run fills the tier");
            check(spill_start_cap(avail(), -1, 0) < kept * 8 * MiB, "start: from free space alone the default would drop entries");
            check(restart(-1, 0, &adopted, &cap) && adopted == kept && cap + MiB >= cap1, "start: default, the restart keeps all");
        }
        {   // a leftover in the folder is not the tier's: not credited, removed by the start
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) > 0, "start: open to find the folder");
            const fs::path dir = s.dir();
            s.close();
            const uint64_t own = ConversationSpill::retained_bytes(sroot, id);
            { std::ofstream(dir / "conv-999.session.tmp") << std::string(4 << 20, 'x'); }
            check(ConversationSpill::retained_bytes(sroot, id) == own && own > kept * 8 * MiB, "start: a leftover is not counted");
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && !fs::exists(dir / "conv-999.session.tmp"),
                  "start: the leftover is removed, every entry kept");
            (void) cap1;
        }
        {   // the folder held by another engine: its files are not credited; under the minimum, nothing of it is touched
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            const fs::path dir = sroot / spill_detail::persist_name(id.model);
            const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
            check(h != spill_detail::no_lock() && ConversationSpill::retained_bytes(sroot, id) == 0, "start: a held folder counts nothing");
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) == 0 && !s.enabled() && metas() == kept,
                  "start: held folder and a full disk: off, its files untouched");
            spill_detail::unlock(h);
            (void) cap1;
        }
        {   // a per-process tier (no persist): sizing as before, from free space alone
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, nullptr, why) == 100 * MiB && !s.persistent(), "start: per-process, the flag");
            s.close();
            others = 300 * MiB;
            ConversationSpill t;
            check(spill_start(t, sroot, avail(), 100, 290 * MiB, nullptr, why) == 0 && why == "the disk is full", "start: per-process, full disk: off");
        }
        fs::remove_all(sroot, ec);
    }
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t hard_cap = uint64_t(4) << 20;   // three entries with exact reservations
#if defined(STRATA_Q4_LITE)
        const uint64_t cap = uint64_t(5) << 20;   // native single-stage reservation includes 1 MiB for tables
#else
        const uint64_t cap = hard_cap;
#endif
        std::string e;
        size_t cleaned = 0, adopted = 99;
        // The shared hard cap covers file and index, including in-flight
        // reservations. Native single-stage replacement is exercised below.
        using Store = SnapshotStore<ConversationStateProvider>;
        {   // Automatic snapshots have unique names; only manual SAVE replaces an existing file.
            Store s;
            check(s.open(proot / "racing-publication", hard_cap, e, nullptr, &A), "publish: open");
            const auto other = s.dir() / "conv-1.session";
            SessionWriteOptions race;
            race.fault = [&](const char* step) {
                if (std::string(step) == "rename") std::ofstream(other) << "prior";
                return 0;
            };
            check(!s.put(img({1, 2}, 1), A, e, nullptr, race) && !s.size() && !s.budget().reserved,
                  "publish: do not overwrite another file");
            std::string contents;
            std::ifstream(other) >> contents;
            check(contents == "prior", "publish: colliding data retained");
        }
        {   // Don't evict a useful file for a write that cannot fit even after all possible evictions.
            const auto path = proot / "quota-pressure";
            Store s;
            uint64_t a = 0, b = 0;
            check(s.open(path, hard_cap, e, nullptr, &A) && s.put(img({1}, 1), A, e, &a), "pressure: seed");
            const auto one = s.bytes();
            s.close();
            check(s.open(path, 2 * one, e, nullptr, &A), "pressure: two-file budget");
            auto large = img({3}, 3);
            large.live.gdn.resize(1536 * 1024);
            SessionWriteOptions fault;
            bool attempted = false;
            fault.fault = [&](const char* step) {
                if (attempted || std::string(step) != "write") return 0;
                attempted = true;
                std::string err;
                check(!s.put(large, A, err) && s.find(a) && s.budget().reserved == one,
                      "pressure: in-flight reservation prevents pointless eviction");
                return 0;
            };
            check(s.put(img({2}, 2), A, e, &b, fault) && attempted, "pressure: outer writer succeeds");
            Store::ReadLease lease({0, 1, 1});
            SavedConversation out;
            check(s.take_serial(a, A, {}, out, e, &lease) && !s.put(large, A, e) &&
                  s.find(b) && s.bytes() == 2 * one && !s.budget().reserved,
                  "pressure: pinned bytes prevent pointless eviction");
            lease.cancel();

            // Block only the oldest payload. Its index can be removed, and B can still make room.
            s.clear();
            check(s.put(img({1}, 1), A, e, &a) && s.put(img({2}, 2), A, e, &b), "pressure: seed LRU pair");
            const auto first = s.entry(0);
            const auto saved = path / "saved";
            fs::rename(first.file, saved);
            fs::create_directory(first.file);
            fs::rename(saved, first.file / "payload");
            check(s.put(img({4}, 4), A, e) && !s.find(a) && !s.find(b) && s.size() == 1 &&
                  s.bytes() == first.bytes + one && !s.budget().over() && !s.budget().reserved,
                  "pressure: skip failed unlink, charge the payload and try the next LRU");
            check(!s.put(large, A, e) && s.size() == 1 && s.bytes() == first.bytes + one,
                  "pressure: pending unlink prevents pointless eviction");
            fs::rename(first.file / "payload", saved);
            fs::remove(first.file);
            fs::rename(saved, first.file);
            check(s.put(img({5}, 5), A, e) && s.size() == 2 && s.bytes() == 2 * one && !fs::exists(first.file),
                  "pressure: retry the failed unlink before reclaiming another entry");
        }
        {   // A failed unlink must not turn an occupied slot into free disk space.
            const auto path = proot / "failed-drop";
            Store s;
            uint64_t serial = 0;
            check(s.open(path, hard_cap, e, nullptr, &A) && s.put(img({1, 2}, 1), A, e, &serial), "drop: seed");
            const auto item = s.entry(0);
            const auto charge = s.bytes();
            s.close();
            check(s.open(path, charge, e, nullptr, &A), "drop: reopen with a one-file budget");
            // A non-empty directory fails remove() even with privileged test runners.
            const auto moved = path / "saved";
            fs::rename(item.file, moved);
            fs::create_directory(item.file);
            fs::rename(moved, item.file / "payload");
            check(!s.drop_serial(serial) && !s.find(serial) && s.bytes() == item.bytes, "drop: keep failed bytes charged");
            check(!s.put(img({3, 4}, 2), A, e) && !s.budget().reserved, "drop: no overcommit");
            fs::rename(item.file / "payload", moved);
            fs::remove(item.file);
            fs::rename(moved, item.file);
            check(s.put(img({3, 4}, 2), A, e) && !fs::exists(item.file) && s.bytes() == charge, "drop: retry once writable");
            s.close();
            check(s.open(path, charge, e, nullptr, &A, &adopted) && adopted == 1 && s.bytes() == charge,
                  "drop: restart accounts for the replacement only");
            s.clear();
            fs::path temp;
            SessionWriteOptions fault;
            fault.fault = [&](const char* step) {
                if (std::string(step) != "rename") return 0;
                for (const auto& f : fs::directory_iterator(s.dir())) {
                    if (f.path().extension() != ".tmp") continue;
                    temp = f.path();
                    break;
                }
                if (!temp.empty()) {
                    fs::rename(temp, moved);
                    fs::create_directory(temp);
                    fs::rename(moved, temp / "payload");
                }
                return EIO;
            };
            check(!s.put(img({5, 6}, 3), A, e, nullptr, fault) && !s.size() && !s.budget().reserved &&
                  !temp.empty() && s.bytes() >= item.bytes, "rollback: account for the writer's temporary");
            if (!temp.empty()) {
                fs::rename(temp / "payload", moved);
                fs::remove(temp);
                fs::rename(moved, temp);
                check(s.put(img({7, 8}, 4), A, e) && !fs::exists(temp) && s.bytes() == charge, "rollback: retry");
            }
            s.close();
            check(s.open(path, hard_cap, e) && s.put(img({9, 10}, 5), A, e, &serial), "private: seed");
            const auto occupied = s.bytes();
            SessionReadLimits limits;
            bool held = false;
            limits.admit = [&](uint64_t, std::string&) { held = occupied && s.bytes() == occupied; return true; };
            SavedConversation out;
            check(s.take_serial(serial, A, limits, out, e) && held && !s.bytes(), "private: charged until read ends");
        }
        {   // A cut chosen at startup can change on the next run, then come back.
            const auto path = proot / "layouts";
            const SessionFileIdentity left{7, 8, 99}, right{7, 9, 99}, foreign{7, 10, 100};
            Store s;
            const std::vector<int32_t> ids{10, 11, 12};
            const std::vector<int32_t> continuation{10, 11, 12, 13};
            auto first = img(ids, 1);
            check(s.open(path, hard_cap, e, nullptr, &left) && s.put(first, left, e), "layout A spill");
            {
                auto f = s.entry(0).file;
                std::ifstream idx(f.replace_extension(".meta"), std::ios::binary);
                char magic[4]{};
                check(idx.read(magic, 4) && std::string(magic, 4) == "SPS1",
                      "a legacy reader must reject the split index even under identical fingerprints");
            }
            const auto bytes = s.bytes();
            s.close();
            check(s.open(path, hard_cap, e, nullptr, &right, &adopted) && !adopted &&
                  !s.best(continuation, {}, true).tokens && s.bytes() == bytes,
                  "layout B accounts A but cannot match it");
            check(s.put(img(ids, 2), right, e) && s.bytes() == 2 * bytes, "B cannot supersede A");
            s.close();
            check(s.open(path, hard_cap, e, nullptr, &left, &adopted) && adopted == 1 &&
                  s.bytes() == 2 * bytes, "restore layout A under the same budget");
            SavedConversation value;
            auto match = s.best(continuation, {}, true);
            check(match.tokens == 3 && s.take_serial(match.serial, left, {}, value, e) &&
                  value.live.gdn == first.live.gdn, "A after B restores A, not B");
            s.close();
            check(s.open(path, hard_cap, e, nullptr, &foreign, &adopted) && !adopted && !s.bytes(),
                  "unrelated config follows the original cleanup policy");
        }
        {   // A longer branch does not necessarily carry the earlier recurrent state.
            const auto path = proot / "branch";
            SessionFileIdentity split{7, 8, 99};
            Store s;
            uint64_t a = 0, b = 0, c = 0;
            auto early = img({1, 2}, 1);
            auto later = img({1, 2, 3}, 2);
            check(s.open(path, hard_cap, e, nullptr, &split) && s.put(early, split, e, &a), "branch: seed");
            s.close();
            const std::vector<int32_t> fork{1, 2, 4};
            check(s.open(path, hard_cap, e, nullptr, &split) && s.put(later, split, e, &b) &&
                  s.best(fork, {}, true).serial == a, "branch: keep the independent boundary after restart");
            later.checkpoints.push_back(early.live);
            check(s.put(later, split, e, &c) && !s.find(a) && !s.find(b) && s.size() == 1 &&
                  s.best(fork, {}, true).serial == c, "branch: replace only when both boundaries survive");
        }
        {   // A is still being read when D is written. Evict B; don't promote A until device acknowledgement.
            Store s;
            uint64_t a = 0, b = 0;
            check(s.open(proot / "borrow", hard_cap, e, nullptr, &A) &&
                  s.put(img({1}, 1), A, e, &a) && s.put(img({2}, 2), A, e, &b) &&
                  s.put(img({3}, 3), A, e), "borrow: fill three entries");
            const auto before = s.find(a);
            Store::ReadLease lease({1, 7, 2});
            SessionReadLimits limits;
            bool wrote = false;
            limits.admit = [&](uint64_t, std::string&) {
                wrote = s.put(img({4}, 4), A, e);
                return true;
            };
            SavedConversation out;
            check(s.take_serial(a, A, limits, out, e, &lease) && wrote && s.find(a) && !s.find(b) &&
                  before && s.find(a)->used == before->used && !s.drop_serial(a), "borrow: pin through read and device copy");
            check(!lease.commit({1, 7, 3}) && s.find(a) && before && s.find(a)->used == before->used &&
                  s.put(img({5}, 5), A, e) && !s.find(a), "borrow: stale slot releases without changing LRU");
            uint64_t live_s = 0;
            check(s.put(img({6}, 6), A, e, &live_s), "borrow: seed before clear");
            const fs::path live_f = s.find(live_s)->file;
            Store::ReadLease clearing({2, 8, 1});
            check(s.take_serial(live_s, A, {}, out, e, &clearing), "borrow: lease before clear");
            s.clear();
            check(fs::exists(live_f) && !clearing.current({2, 8, 1}), "clear hides but keeps borrowed file until release");
            check(!clearing.commit({2, 8, 1}) && !fs::exists(live_f) && !s.size() && !s.bytes(),
                  "clear drains borrowed entry cleanly on release");
        }
        {   // Reading a larger entry changes its LRU position, not restart retention.
            const auto path = proot / "unequal";
            Store s;
            auto large = img({1}, 1);
            large.live.gdn.resize(2 << 20, 1);
            constexpr auto limit = 4 * (uint64_t(1) << 20) + 8192;
            check(s.open(path, limit, e, nullptr, &A) && s.put(large, A, e) &&
                  s.put(img({2}, 2), A, e) && s.put(img({3}, 3), A, e), "publish three unequal entries");
            const auto used = s.bytes();
            SavedConversation out;
            check(s.take(0, A, {}, out, e) && out.live.gdn == large.live.gdn, "touch the largest entry");
            s.close();
            check(s.open(path, limit, e, nullptr, &A, &adopted) && adopted == 3 && s.bytes() == used,
                  "restart keeps all entries within hard_cap");
            check(s.put(img({4}, 4), A, e) && s.size() == 3 &&
                  !s.best(std::vector<int32_t>{2, 0}, {}, true).tokens &&
                  s.best(std::vector<int32_t>{1, 0}, {}, true).tokens == 1,
                  "the next write uses the restored LRU order");
        }
        {   // Mixed-size persistent workload: short entries must not starve larger snapshots (including > hard_cap/3).
            const auto path = proot / "mixed";
            Store s;
            auto sized = [&](int key, size_t nbytes, uint8_t fill = 1) {
                auto x = img({key}, fill);
                x.live.gdn.assign(nbytes, fill);
                return x;
            };
            check(s.open(path, hard_cap, e, nullptr, &A) && s.put(sized(1, 4096), A, e), "mixed: measure unit");
            const auto unit = s.bytes();
            s.close();
            const uint64_t mcap = 6 * unit;
            check(s.open(path, mcap, e, nullptr, &A), "mixed: reopen at 6x unit");
            for (int i = 2; i <= 6; ++i) check(s.put(sized(i, 4096), A, e), "mixed: fill with small");
            int large_ok = 0;
            for (int k = 0; k < 8; ++k) {
                const size_t nbytes = (k % 2 == 0) ? 8192 : 16384; // 2x and ~4x unit (> hard_cap/3)
                if (s.put(sized(100 + k, nbytes, (uint8_t) (k + 1)), A, e)) ++large_ok;
                check(!s.budget().over() && s.budget().reserved == 0, "mixed: hard cap held after large put");
                if (k == 3) {
                    const size_t before_restart = s.size();
                    const uint64_t bytes_before = s.bytes();
                    s.close();
                    check(s.open(path, mcap, e, nullptr, &A, &adopted) && adopted == before_restart &&
                          s.bytes() == bytes_before, "mixed: restart preserves all valid entries");
                }
                check(s.put(sized(200 + k, 4096), A, e), "mixed: alternating small put");
            }
            check(large_ok == 8, "mixed: all 8/8 large snapshots admitted without starvation");
            SavedConversation back;
            const auto m = s.best(std::vector<int32_t>{107, 0}, {}, true);
            check(m.tokens == 1 && s.take_serial(m.serial, A, {}, back, e) && back.live.gdn.size() == 16384 &&
                  back.live.gdn[0] == 8, "mixed: >hard_cap/3 snapshot reads back byte for byte");
        }
        {   // Restart with a small unremovable orphan and lowered cap evicts LRU instead of failing open().
            const auto path = proot / "orphan-restart";
            Store s;
            check(s.open(path, hard_cap, e, nullptr, &A) && s.put(img({1}, 1), A, e) && s.put(img({2}, 2), A, e), "orphan: seed");
            const auto one = s.bytes() / 2;
            const fs::path dir = s.dir();
            s.close();
            const fs::path orphan = dir / "conv-99.tmp";
            { std::ofstream f(orphan, std::ios::binary); f << std::string(1024, (char) 0x7a); }
            bool tested = false;
#if !defined(_WIN32)
            if (::geteuid() != 0) {
                fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace, ec);
                check(!s.open(path, one + 2048, e, nullptr, &A, &adopted), "orphan: read-only over-cap refuses cleanly");
                fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
                check(s.open(path, one + 2048, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(orphan),
                      "orphan: lowered cap evicts LRU and removes orphan");
                tested = true;
            }
#endif
            if (!tested) check(s.open(path, one + 2048, e, nullptr, &A, &adopted) && adopted == 1, "orphan: lowered cap evicts LRU");
            s.close();
        }
        {   // A peer entry is borrowed, never charged to the reader or removed from the owner.
            const auto source = proot / "peer-owner";
            Store writer, reader;
            check(writer.open(source, hard_cap, e, nullptr, &A) && writer.put(img({71, 72}, 7), A, e), "peer: seed");
            check(reader.open(proot / "peer-reader", hard_cap, e, nullptr, &A, nullptr, {source}) &&
                  reader.peer_folders() == 1 && reader.bytes() == 0, "peer: own budget excludes remote files");
            const auto m = reader.best(std::vector<int32_t>{71, 72, 73}, {}, true);
            SavedConversation other;
            Store::ReadLease lease({});
            check(m.tokens == 2 && reader.take_serial(m.serial, A, {}, other, e, &lease), "peer: borrow");
            reader.clear();
            lease.cancel();
            check(reader.bytes() == 0 && writer.take_serial(writer.entry(0).serial, A, {}, other, e),
                  "peer: cancelling a lease after clear preserves the owner's payload");
        }
        {   // Exact reservations can admit a second writer beside a read lease.
            Store s;
            check(s.open(proot / "in-flight", hard_cap, e, nullptr, &A) &&
                  s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({20, 21}, 8), A, e) &&
                  s.put(img({30, 31}, 9), A, e), "in-flight: fill the hard cap");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            // When room exists (below cap) or an entry is pinned, failed writes never drop it and return their reservation.
            SessionWriteOptions opt;
            opt.fault = [](const char* step) { return std::string(step) == "write" ? ENOSPC : 0; };
            {
                Store::ReadLease pin_old({0, 1, 1});
                SavedConversation tmp_back;
                check(s.take_serial(old.serial, A, {}, tmp_back, e, &pin_old), "pin old entry before fault checks");
                check(!s.put(img({1, 2, 3, 4, 5}, 6), A, e, nullptr, opt), "ENOSPC refuses replacement");
                check(fs::exists(oldf) && s.find(old.serial).has_value() && s.budget().reserved == 0,
                      "failed replacement preserves pinned original and returns reservation");
                bool interleaved = false;
                opt.fault = [&](const char* step) {
                    if (std::string(step) != "write" || interleaved) return 0;
                    interleaved = true;
                    const auto held = s.budget();
                    std::string other_error;
                    check(held.reserved > 0 && held.used + held.reserved <= held.cap, "pending write counts against hard cap");
                    check(s.put(img({91, 92}, 7), A, other_error) && s.budget().used + s.budget().reserved <= s.budget().cap,
                          "concurrent writer respects outstanding reservation and hard cap");
                    return ENOSPC;
                };
                check(!s.put(img({80, 81}, 8), A, e, nullptr, opt) && interleaved &&
                      s.budget().reserved == 0 && !s.budget().over() && s.find(old.serial).has_value(),
                      "failed write returns reservation beside concurrent commit");
                opt = {};
                opt.min_free_bytes = UINT64_MAX;
                check(!s.put(img({1, 2, 3, 4, 5}, 6), A, e, nullptr, opt) && fs::exists(oldf) &&
                      s.find(old.serial) && !s.budget().reserved, "free-space floor preserves pinned entry");
                check(pin_old.commit({0, 1, 1}), "commit refreshes pinned entry LRU");
            }
            check(s.put(img({20, 21}, 9), A, e) && s.put(img({30, 31}, 4), A, e), "re-seed unrelated entries");
            check(s.find(old.serial).has_value() && s.size() == 3, "old entry still present");
        }
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            SavedConversation back;
            {   // a read refused for RAM (limits.admit says no) leaves the entry in place: it reads back once RAM allows
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string e3;
                check(!s.take_serial(m.serial, A, tight, back, e3, nullptr, &ram_short) && ram_short && back.live.ids.empty(),
                      "RAM refusal: no read, reported as short of RAM");
                check(s.size() == 3 && s.find(m.serial), "RAM refusal: the entry stays");
            }
            SessionReadLimits denied;
            denied.admit = [](uint64_t, std::string& why) { why = "synthetic pressure"; return false; };
            back.live.ids = {77};
            const auto before = s.find(m.serial)->used;
            check(!s.take_serial(m.serial, A, denied, back, e) && e.find("synthetic pressure") != std::string::npos &&
                  s.find(m.serial) && s.size() == 3 && back.live.ids == std::vector<int32_t>{77},
                  "transient RAM refusal keeps the persistent entry and the destination");
            check(s.find(m.serial)->used == before, "refusing a read must not update LRU");
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix; an entry that is no prefix is never removed for it
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 3 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: entries that are no prefix stay");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            // #11200: an equal-length snapshot is not extended and must keep its persistent SSD copy intact
            check(s.drop_superseded({1, 2, 3}, {}, true).empty() && s.size() == 2 && fs::exists(oldf) && fs::exists(oldm),
                  "drop: an equal-length identical snapshot is kept on SSD (#11200)");
            // put() still deduplicates equal-length snapshots written to SSD directly
            check(s.put(img({50, 51}, 9), A, e2) && s.size() == 2, "put: equal-length SSD write replaces prior SSD copy");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        fs::remove_all(proot, ec);
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    {   // an agent conversation (its reply re-rendered by the client): the parked newer snapshot deletes the spilled older one
        auto agent = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 3);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); c.gdn.assign(4096, 4); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::vector<int32_t> root, body, old_tail, new_tail;
        for (int32_t i = 1; i <= 40; ++i) root.push_back(i);
        for (int32_t i = 100; i < 180; ++i) body.push_back(i);
        for (int32_t i = 500; i < 520; ++i) old_tail.push_back(i);
        for (int32_t i = 600; i < 630; ++i) new_tail.push_back(i);
        auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const auto mid = join(root, std::vector<int32_t>(body.begin(), body.begin() + 40));
        const fs::path d = fs::temp_directory_path() / ("strata-spill-agent-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{31, 41};
        std::string er;
        ConversationSpill sp;
        check(sp.open(d, uint64_t(64) << 20, er), "agent: the tier opens");
        const auto older = join(join(root, body), old_tail);
        check(sp.put(agent(older, {root, mid, join(join(root, body), std::vector<int32_t>(old_tail.begin(), old_tail.begin() + 10))}), id, er) &&
              sp.size() == 1, "agent: the older snapshot is spilled");
        const auto next = join(join(join(root, body), new_tail), std::vector<int32_t>{700, 701});
        const ConversationCheckpoint kroot = [&] { ConversationCheckpoint c; c.ids = root; return c; }();
        const ConversationCheckpoint kmid = [&] { ConversationCheckpoint c; c.ids = mid; return c; }();
#define SPILL_CHAIN(...) 0, std::vector<ConversationCheckpoint> __VA_ARGS__
        check(sp.drop_superseded(next, {}, true).empty() && sp.size() == 1, "agent: without the chain nothing is known");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot})).empty() && sp.size() == 1, "agent: a chain without the checkpoint keeps it");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: the chain holds the deepest checkpoint the new prompt extends: deleted");
        // non-persistent scratch tier: equal-length identical snapshot is still dropped to reclaim SSD space
        check(sp.put(agent(older, {root, mid}), id, er) && sp.size() == 1, "agent: re-spill on non-persistent tier");
        check(sp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: non-persistent tier drops equal-length copy when parked in RAM");
        // #11200: persistent tier keeps an equal-length identical snapshot (even with checkpoints),
        // while still dropping an equal-length rewritten-tail snapshot whose final IDs changed
        {
            const fs::path dp = fs::temp_directory_path() / ("strata-spill-agent-persist-" + std::to_string(std::random_device{}()));
            size_t adp = 0;
            ConversationSpill spp;
            check(spp.open(dp, uint64_t(64) << 20, er, nullptr, &id, &adp), "agent-persist: tier opens");
            check(spp.put(agent(older, {root, mid}), id, er) && spp.size() == 1, "agent-persist: spilled");
            check(spp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})).empty() && spp.size() == 1,
                  "agent-persist: equal-length identical snapshot with checkpoints is kept (#11200)");
            auto same_len_rewritten = older;
            for (size_t k = same_len_rewritten.size() - old_tail.size(); k < same_len_rewritten.size(); ++k)
                same_len_rewritten[k] += 1000;
            check(same_len_rewritten.size() == older.size() &&
                  spp.drop_superseded(same_len_rewritten, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) &&
                  spp.size() == 0,
                  "agent-persist: equal-length rewritten-tail snapshot is still dropped (#11200)");
            spp.close();
            std::error_code ecp;
            fs::remove_all(dp, ecp);
        }
        std::error_code ec2;
        fs::remove_all(d, ec2);
    }
    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.drop_superseded({30, 31, 32}, {}, true).empty(), "drop_superseded on an empty tier returns empty");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        constexpr uint64_t bytes = 250000000;
        check(c.round_trip_ms(bytes) == 500.0 && c.threshold_ms(bytes) == 625.0, "the spill threshold includes the margin");
        check(!c.worth(1100, bytes) && !c.worth(1250, bytes) && c.worth(1252, bytes),
              "a 550 ms reread exceeds the raw round trip but only a reread above 625 ms warrants a spill");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (400 ms against about 1.25 x 380 ms)");
        check(c.worth(8000, 350000000), "an 8K one is (1600 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: the same 2K conversation is worth spilling
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(slow.worth(2000, 264000000), "on a slower card a 2K conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s), "wait_idle_until returns true once drained");
            check(third_in.load() && w.idle(), "the queue drains");
            held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 3, "the idle writer still holds all three completions, including the failed write");
            auto done = w.take_done();
            held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 0, "take_done transfers the held images to the caller");
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        {   // #9664: wait_done returns once one image is written, not when the writer is idle
            Gate g3, g4;
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { (v == 1 ? g3 : g4).enter(); return 1; });
            check(!w.wait_done(), "wait_done on an idle writer with nothing written: false at once");
            w.push(1);
            g3.wait_entered(1);
            w.push(2);
            std::atomic<bool> got{false};
            std::thread t([&] { got = w.wait_done(); });
            std::this_thread::sleep_for(100ms);
            check(!got.load(), "wait_done waits while the first is being written");
            g3.release();
            g4.wait_entered(1);   // the first is done, the second is in flight
            t.join();
            check(got.load() && !w.idle() && w.take_done().size() == 1, "wait_done returns with the first written, the second in flight");
            g4.release();
            check(w.wait_done() && w.take_done().size() == 1, "and again for the second");
            check(!w.wait_done(), "then nothing is left to wait for");
        }
        {   // wait_idle_until returns false when a write is still active past the deadline, then true after release
            Gate g5;
            BackgroundWriter<int> w([&](const int&) -> uint64_t { g5.enter(); return 1; });
            w.push(42);
            g5.wait_entered(1);
            check(!w.wait_idle_until(std::chrono::steady_clock::now() + 50ms), "wait_idle_until times out while busy");
            g5.release();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s) && w.idle(), "wait_idle_until succeeds once idle");
        }
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            // Q4-73 (#8357): default temporary tier also keeps entry + file intact when RAM refuses the read
            {
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string te;
                check(!sp.take_serial(m.serial, id, tight, back, te, nullptr, &ram_short) && ram_short && back.live.ids.empty(),
                      "temporary tier RAM refusal: no read, reported as short of RAM");
                check(sp.find(m.serial).has_value() && sp.size() == 6, "temporary tier RAM refusal: entry stays");
            }
            check(sp.drop_superseded({2, 3, 4}, {}, true, 0, {}, m.serial).empty() &&
                  sp.find(m.serial), "post-write cleanup preserves the newly written temporary entry");
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        sp.close();
    }
    {   // #11116: SSD spill write and read forward SessionWriteOptions / SessionReadLimits progress and phase callbacks
        SavedConversation big;
        big.live.ids = {10, 20, 30, 40};
        big.live.gdn.assign(1 << 20, 0x5a);
        big.cvec = true;
        const SessionFileIdentity id{77, 88};
        ConversationSpill sp;
        std::string perr;
        check(sp.open(root, uint64_t(64) << 20, perr), "progress: open tier");
        int w_prog = 0, w_phase = 0, r_prog = 0;
        uint64_t w_last_done = 0, r_last_done = 0;
        SessionWriteOptions wopts;
        wopts.progress = [&](uint64_t done, uint64_t) { ++w_prog; w_last_done = done; };
        wopts.phase = [&](const char*, uint64_t) { ++w_phase; };
        uint64_t serial = 0;
        check(sp.put(big, id, perr, &serial, wopts) && serial != 0, "progress: put succeeds");
        check(w_prog >= 2 && w_last_done >= (1u << 20), "progress: put fires progress callbacks");
        check(w_phase >= 1, "progress: put fires phase callbacks (flush/publish)");
        SessionReadLimits rlim;
        rlim.progress = [&](uint64_t done, uint64_t) { ++r_prog; r_last_done = done; };
        SavedConversation back;
        check(sp.take_serial(serial, id, rlim, back, perr) && back.live.gdn == big.live.gdn, "progress: take_serial succeeds");
        check(r_prog >= 1 && r_last_done >= (1u << 20), "progress: take_serial fires progress callbacks");
        sp.close();
    }
#if defined(STRATA_Q4_LITE)
    {   // --session-min-free-mib on every write.  Simulated disk: free space is what the tier's files leave of `disk`.
        constexpr uint64_t MiB = uint64_t(1) << 20, floor = 4096 * MiB;
        const fs::path froot = fs::temp_directory_path() / ("strata-spill-floor-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{61, 62};
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {tag, tag + 1};
            s.live.gdn.assign(1 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        std::string e;
        ConversationSpill sp;
        check(sp.open(froot, 5 * MiB, e, nullptr, &id) && sp.persistent(), "floor: a persistent tier for three entries");
        const fs::path dir = sp.dir();
        auto on_disk = [&] {
            uint64_t b = 0; std::error_code e2;
            for (const auto& f : fs::directory_iterator(dir, e2)) if (f.is_regular_file(e2)) b += f.file_size(e2);
            return b;
        };
        uint64_t disk = floor + 100 * MiB;
        SessionWriteOptions wo;
        wo.min_free_bytes = floor;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = disk - on_disk(); return true; };
        SessionError kind = SessionError::io;
        check(session_space_ok("x", 100 * MiB, wo, e) && !session_space_ok("x", 100 * MiB + 1, wo, e, &kind) && kind == SessionError::storage,
              "floor: exactly the minimum left passes, a byte less does not");
        for (int32_t k = 1; k <= 3; ++k) check(sp.put(img(10 * k), id, e, nullptr, wo, &kind) && kind == SessionError::none, "floor: room: written");
        disk = floor + on_disk() - 2 * MiB;
        const uint64_t before = on_disk();
        check(!sp.put(img(40), id, e, nullptr, wo, &kind) && kind == SessionError::storage, "floor: a write that would pass the minimum is refused");
        check(e == "not enough disk space (2 MiB with the writes in flight plus a reserve of 4096 MiB needed, 4094 MiB free and " + std::to_string(sp.bytes() >> 20) +
              " MiB in entries that could go)", "floor: the refusal names the write's size, not what is missing");
        check(sp.size() == 3 && on_disk() == before && sp.budget().reserved == 0, "floor: the refused write evicted nothing and left no file");
        disk = floor + on_disk() + 3 * MiB / 2;
        check(sp.put(img(40), id, e, nullptr, wo, &kind) && sp.size() == 3 && disk - on_disk() >= floor, "floor: a full tier still takes a write it makes room for");
        check(sp.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "floor: ...by its least recently used entry");
        disk = floor + on_disk() - MiB / 2;
        check(sp.put(img(45), id, e, nullptr, wo, &kind) && sp.size() == 1 && disk - on_disk() >= floor,
              "floor: under the minimum the tier makes room with its own entries");
        disk = floor + on_disk() - MiB;
        check(session_space_ok("x", MiB, wo, e, nullptr, nullptr, 2 * MiB) && !session_space_ok("x", MiB + 1, wo, e, nullptr, nullptr, 2 * MiB),
              "floor: ...exactly enough with what is freed passes, a byte less does not");
        while (sp.size() > 0) sp.drop(0);
        disk = floor + 5 * MiB / 2;
        SessionWriteOptions outer = wo;
        bool tried = false, second = true;
        outer.progress = [&](uint64_t, uint64_t) {
            if (tried) return;
            tried = true;
            std::string e2;
            second = sp.put(img(60), id, e2, nullptr, wo);
        };
        check(sp.put(img(50), id, e, nullptr, outer) && tried && !second, "floor: a write in flight counts");
        SessionWriteOptions beat = wo;
        int beats = 0, phases = 0;
        beat.progress = [&](uint64_t, uint64_t) { ++beats; };
        beat.phase = [&](const char*, uint64_t) { ++phases; };
        disk = floor + on_disk();
        check(!sp.put(img(80), id, e, nullptr, beat, &kind) && kind == SessionError::storage && beats == 0 && phases == 0 && sp.size() == 1,
              "floor: with callbacks set the minimum still refuses, before the file is begun");
        disk = floor + on_disk() + 5 * MiB / 2;
        check(sp.put(img(80), id, e, nullptr, beat, &kind) && beats > 0 && phases > 0, "floor: ...and an accepted write reports to them");
        while (sp.size() > 0) sp.drop(0);
        SessionWriteOptions exact = wo;
        uint64_t room = floor + img(90).bytes() + MiB;
        exact.free_space = [&](const std::string&, uint64_t& out) { out = room; return true; };
        check(!sp.put(img(90), id, e, nullptr, exact, &kind) && kind == SessionError::storage, "floor: the index file counts");
        room += 4096;
        check(sp.put(img(90), id, e, nullptr, exact, &kind) && sp.size() == 1, "floor: ...with room for it: written");
        int asked = 0;
        exact.free_space = [&](const std::string&, uint64_t& out) { out = asked++ == 0 ? 2 * floor : floor; return true; };
        const uint64_t held = on_disk();
        check(!sp.put(img(91), id, e, nullptr, exact, &kind) && kind == SessionError::storage && asked == 2 && on_disk() == held && sp.budget().reserved == 0,
              "floor: the file write checks once more");
        disk = 0;
        wo.free_space = [](const std::string&, uint64_t&) { return false; };
        check(!sp.put(img(70), id, e, nullptr, wo, &kind) && kind == SessionError::io, "floor: free space unknown: refused");
        wo.min_free_bytes = 0;
        check(sp.put(img(70), id, e, nullptr, wo, &kind), "floor: 0 is no check");
        sp.close();
        fs::remove_all(froot, ec);
    }
    {   // the same with the disk's real free space
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path nroot = fs::temp_directory_path() / ("strata-spill-native-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{71, 72};
        SavedConversation old, longer;
        old.live.ids = {1, 2, 3};
        for (uint64_t i = 0; i < MiB; ++i) old.live.gdn.push_back((uint8_t) (i * 31 >> 3));
        old.cvec = true;
        longer = old;
        longer.live.ids.push_back(4);
        std::string e;
        std::error_code e2;
        auto avail = [&] { const fs::space_info i = fs::space(nroot, e2); return e2 ? 0 : (uint64_t) i.available; };
        ConversationSpill sp;
        check(sp.open(nroot, 5 * MiB / 2, e, nullptr, &id) && sp.persistent() && sp.put(old, id, e), "native: a persistent tier with room for one entry");
        const uint64_t start = avail();
        SessionWriteOptions wo;
        wo.min_free_bytes = start > 128 * MiB ? start - 32 * MiB : 0;
        if (wo.min_free_bytes) {
            std::vector<char> block(MiB);
            std::mt19937 rng(1);
            for (char& c : block) c = (char) rng();
            std::ofstream fill(nroot / "fill", std::ios::binary);
            for (int i = 0; i < 64; ++i) fill.write(block.data(), (std::streamsize) block.size());
        }
        auto under = [&] { return avail() + 16 * MiB < wo.min_free_bytes; };
        SessionError kind = SessionError::none;
        const bool before = under(), refused = !sp.put(longer, id, e, nullptr, wo, &kind), after = under();
        const uint64_t reserved = sp.budget().reserved;
        sp.close();
        fs::remove(nroot / "fill", e2);
        if (before && after) {
            size_t adopted = 0;
            SavedConversation back;
            check(refused && kind == SessionError::storage && reserved == 0, "native: under the minimum: refused");
            check(sp.open(nroot, 5 * MiB / 2, e, nullptr, &id, &adopted) && adopted == 1 && sp.take(0, id, {}, back, e) &&
                  back.live.ids == old.live.ids && back.live.gdn == old.live.gdn, "native: after a restart the old entry is read back in full");
            sp.close();
        } else std::printf("native: too little disk space here, or it did not fall as expected: refusal not tested\n");
        fs::remove_all(nroot, ec);
    }
    {   // the idle writer on a tier smaller than the parked set
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path groot = fs::temp_directory_path() / ("strata-spill-guard-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{51, 52};
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {1000 + tag, 7};
            s.live.gdn.assign(1 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        auto key = [](const SavedConversation& s) { return (uint64_t) s.live.ids[0] * 1000003ull + s.live.ids.size(); };
        std::vector<SavedConversation> parked;
        for (int32_t k = 0; k < 12; ++k) parked.push_back(img(k));
        SavedConversation live = img(100);
        std::string e;
        ConversationSpill sp;
        check(sp.open(groot, 17 * MiB / 2, e, nullptr, &id), "idle: a tier for 7 of 12");
        SpillWriteGuard g([&](uint64_t serial) { return sp.holds(serial); });
        uint64_t avail = UINT64_MAX / 2;
        SessionWriteOptions wo;
        wo.min_free_bytes = 1;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = avail; return true; };
        std::vector<int> writes(parked.size(), 0);
        int live_writes = 0;
        auto write = [&](const SavedConversation& s, uint64_t keep) {
            uint64_t serial = 0;
            SessionError kind = SessionError::none;
            if (sp.put(s, id, e, &serial, wo, &kind, keep)) { g.written(key(s), serial); return true; }
            g.refused(key(s), kind);
            return false;
        };
        auto idle_period = [&] {
            g.next_period();
            int n = 0;
            for (bool more = true; more && n < 100;) {
                more = false;
                if (!g.skip(key(live), true) && write(live, 0)) { ++live_writes; ++n; more = true; continue; }
                for (size_t i = 0; i < parked.size() && !more; ++i)
                    if (!g.skip(key(parked[i])) && write(parked[i], g.held(key(live), true))) { ++writes[i]; ++n; more = true; }
            }
            return n;
        };
        check(idle_period() == 13 && live_writes == 1 && std::count(writes.begin(), writes.end(), 1) == 12, "idle: one pass writes each once");
        check(sp.size() == 7 && g.held(key(live), true) != 0, "idle: the live conversation is among the 7 the tier keeps");
        check(idle_period() == 0 && idle_period() == 0, "idle: then quiet");
        check(sp.drop_superseded(live.live.ids, {}, true).empty() && g.held(key(live)) != 0, "idle: parked unchanged, it is still on the tier");
        parked[2].live.ids.push_back(9);
        check(idle_period() == 1 && writes[2] == 2, "idle: a conversation that changed is written again");
        sp.drop_serial(g.held(key(live), true));
        check(idle_period() == 1 && live_writes == 2, "idle: the live conversation is written back");
        parked[5].live.ids.push_back(9);
        avail = 0;
        check(idle_period() == 0, "idle: no disk space: not written");
        avail = UINT64_MAX / 2;
        check(g.skip(key(parked[5])), "idle: not tried again in the same period");
        check(idle_period() == 1 && writes[5] == 2, "idle: written in the next period, once there is space");
        parked[6].live.ids.push_back(9);
        parked[6].live.gdn.assign(16 << 20, 1);
        check(idle_period() == 0 && !sp.put(parked[6], id, e, nullptr, wo) && sp.size() > 0, "idle: larger than the tier: refused");
        g.next_period();
        check(g.skip(key(parked[6])), "idle: ...and not tried again in that state");
        {
            ConversationSpill one;
            uint64_t kept = 0;
            SessionError kind = SessionError::io;
            check(one.open(groot / "one", 5 * MiB / 2, e) && one.put(live, id, e, &kept), "keep: a tier for one entry");
            check(!one.put(parked[0], id, e, nullptr, {}, &kind, kept) && kind == SessionError::none && one.find(kept), "keep: never evicted for this write");
            check(one.put(parked[0], id, e) && !one.find(kept), "keep: without it the entry goes, as before");
        }
        {
            ConversationSpill t;
            uint64_t live_sn = 0;
            check(t.open(groot / "trim", 5 * MiB, e, nullptr, &id) && t.put(img(200), id, e, &live_sn) && t.put(img(201), id, e), "trim: two entries");
            SavedConversation grows = img(202);
            SessionWriteOptions grow;
            grow.min_free_bytes = 1;
            grow.free_space = [&](const std::string&, uint64_t& out) { grows.live.gdn.resize(3 * MiB); out = avail; return true; };
            check(t.put(grows, id, e, nullptr, grow, nullptr, live_sn) && t.size() == 2 && t.holds(live_sn) && !t.budget().over(), "trim: the kept entry stays");
        }
        {
            // The single-stage estimate includes 1 MiB of tables per write.
            // Two estimates plus a borrowed file exceed 5 MiB even after eviction.
            ConversationSpill t;
            uint64_t serial = 0;
            check(t.open(groot / "reserve", 5 * MiB, e, nullptr, &id) && t.put(img(300), id, e, &serial),
                  "native reserve: seed");
            ConversationSpill::ReadLease lease({0, 1, 1});
            SavedConversation back;
            check(t.take_serial(serial, id, {}, back, e, &lease), "native reserve: borrow");
            SessionWriteOptions outer;
            bool nested = false;
            outer.fault = [&](const char* step) {
                if (nested || std::string(step) != "write") return 0;
                nested = true;
                std::string why;
                const auto before = t.budget();
                check(!t.put(img(302), id, why) && t.find(serial) && t.budget().reserved == before.reserved &&
                      !t.budget().over(), "native reserve: reject the second estimate and retain the lease");
                return ENOSPC;
            };
            check(!t.put(img(301), id, e, nullptr, outer) && nested && !t.budget().reserved &&
                  t.size() == 1 && lease.commit({0, 1, 1}), "native reserve: release only the failed writer");
            auto grows = img(303);
            SessionWriteOptions grow;
            grow.min_free_bytes = 1;
            grow.free_space = [&](const std::string&, uint64_t& out) { grows.live.gdn.resize(6 * MiB); out = avail; return true; };
            check(!t.put(grows, id, e, nullptr, grow) && t.holds(serial) && t.size() == 1 && !t.budget().reserved,
                  "native reserve: oversized growth preserves the existing file");
        }
        g.clear();
        check(!g.skip(key(parked[6])), "idle: clear() forgets everything");
        sp.close();
        fs::remove_all(groot, ec);
    }
    {   // a grown conversation: its older copies, in RAM and on the tier, go only once the new snapshot is safe
        constexpr uint64_t MiB = uint64_t(1) << 20;
        const fs::path croot = fs::temp_directory_path() / ("strata-spill-commit-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{71, 72};
        auto img = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 1);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::string e;
        ConversationSpill sp;
        check(sp.open(croot, 64 * MiB, e, nullptr, &id), "commit: a persistent tier");
        ConversationCache cache(64 * MiB, 2);
        const SavedConversation older = img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}});
        const SavedConversation grown = img({1, 2, 3, 20, 30, 901}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
        const std::vector<int32_t> prompt = {1, 2, 3, 20, 900, 5}, other = {500, 501, 5};
        const uint64_t need = grown.bytes(), theirs = older.bytes();
        check(sp.put(older, id, e) && cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})) && cache.size() == 2,
              "commit: the older copy in RAM and on the tier, another conversation in RAM");
        const uint64_t first = cache.serial_at(0);
        SessionWriteOptions wo;
        uint64_t ram = UINT64_MAX / 2;
        bool takes = false;
        sp.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
        size_t aside = 0, made_way = 0;
        auto save = [&](bool to_disk) {
            SupersededCopies copies(cache);
            copies.take(grown.live.ids, grown.live.imgs, grown.checkpoints, grown.cvec);
            aside = copies.size();
            made_way = 0;
            if (!to_disk && !cache.make_room(need)) return false;
            const EvictForRam r = evict_for_ram([&] { return conversation_memory_admit(copies.without(ram), need, 0); },
                [&] { return copies.without(ram); },
                [&]() -> size_t { const size_t b = to_disk ? 0 : cache.oldest_evictable_bytes(); if (b && cache.evict_oldest()) ram += b; return b; }, 2);
            if (!r.fits || !copies.make_way(ram, need, [&] { return !to_disk || (takes && sp.can_put(sp.states(grown), need, e)); }, &made_way)) return false;
            if (to_disk && !sp.put(grown, id, e, nullptr, wo)) return false;
            if (!to_disk && !cache.put(SavedConversation(grown))) return false;
            copies.release();
            return true;
        };
        auto kept = [&] {
            return aside == 1 && cache.size() == 2 && cache.serial_at(0) == first && cache.best(prompt, {}, true).tokens == 5 &&
                   sp.size() == 1 && sp.best(prompt, {}, true).tokens == 5;
        };
        ram = need - 1;
        check(!save(true) && kept() && made_way == 0, "commit: RAM short beside the older copy, the tier does not take it: it stays");
        takes = true;
        ram = need - theirs - 1;
        check(!save(true) && kept(), "commit: RAM short even without it: it stays");
        ram = UINT64_MAX / 2;
        wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
        check(!save(true) && kept(), "commit: a write that fails at its last step keeps both");
        wo.fault = {};
        ram = need - 1;
        check(save(true) && made_way == 1 && cache.size() == 1 && cache.best(other, {}, true).tokens == 2,
              "commit: RAM short beside the older copy, the tier takes it: it makes way, the snapshot is written");
        check(sp.size() == 1 && sp.best(std::vector<int32_t>{1, 2, 3, 20, 30, 901, 5}, {}, true).tokens == 6, "commit: the tier holds the grown one");
        for (const bool tight : {false, true}) {
            ConversationCache c2(64 * MiB, 2);
            std::swap(cache, c2);
            check(cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})), "commit: a full cache");
            ram = tight ? need - 1 : UINT64_MAX / 2;
            check(save(false) && made_way == (tight ? 1 : 0) && cache.evictions() == 0 && cache.size() == 2 && cache.best(other, {}, true).tokens == 2 &&
                  cache.best(prompt, {}, true).tokens == 4, "commit: a park RAM takes replaces the older copy and evicts nothing, as before");
        }
        {
            ConversationSpill one;
            check(one.open(croot / "one", 5 * MiB / 2, e, nullptr, &id) && one.put(older, id, e), "replace: a tier for one");
            wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            check(!one.put(grown, id, e, nullptr, wo) && one.best(prompt, {}, true).tokens == 5 && one.budget().reserved == 0,
                  "replace: a failed write leaves the older entry");
            one.close();
            {
                ConversationSpill next;
                size_t adopted = 0;
                SavedConversation back;
                check(next.open(croot / "one", 5 * MiB / 2, e, nullptr, &id, &adopted) && adopted == 1 && next.take(0, id, {}, back, e) &&
                          back.live.ids == older.live.ids && back.live.gdn == older.live.gdn && back.checkpoints.size() == older.checkpoints.size(),
                      "replace: after a failed write the reopened tier reads the older entry back in full");
            }
            check(one.open(croot / "one", 5 * MiB / 2, e, nullptr, &id) && one.size() == 1, "replace: again");
            wo.fault = {};
            bool there = false;
            wo.progress = [&](uint64_t, uint64_t) { there = one.best(prompt, {}, true).tokens == 5; };
            check(one.put(grown, id, e, nullptr, wo) && there && one.size() == 1 && one.best(prompt, {}, true).tokens == 4 && !one.budget().over(),
                  "replace: it is there until the grown one is, then goes");
            std::vector<int32_t> big(1 << 19, 9);
            std::copy_n(grown.live.ids.begin(), 6, big.begin());
            const SavedConversation large = img(std::move(big), {{1, 2, 3, 20, 30, 901}});
            check(!one.can_put(one.states(large), large.bytes(), e) && !one.put(large, id, e) && one.size() == 1, "replace: larger than the tier: refused, it stays");
            wo.progress = [](uint64_t, uint64_t) { throw 1; };
            const SavedConversation more = img({1, 2, 3, 20, 30, 901, 7}, {{1, 2, 3, 20, 30}});
            bool threw = false;
            try { (void) one.put(more, id, e, nullptr, wo); } catch (int) { threw = true; }
            check(threw && one.size() == 1 && !one.entry(0).leaving && one.budget().reserved == 0, "replace: an exception leaves nothing promised");
            wo.progress = {};
        }
        {
            ConversationSpill tmp;
            check(tmp.open(croot / "tmp", 5 * MiB / 2, e) && !tmp.persistent() && tmp.put(older, id, e), "temporary: a tier for one");
            bool there = false, past = false;
            SessionWriteOptions w;
            w.progress = [&](uint64_t, uint64_t) { there = tmp.best(prompt, {}, true).tokens == 5; past = tmp.budget().over(); };
            w.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            check(!tmp.put(grown, id, e, nullptr, w) && there && past && tmp.size() == 1 && tmp.budget().reserved == 0 && !tmp.budget().over(),
                  "temporary: a failed write leaves the older entry, and the tier is under its cap again");
            SavedConversation back;
            check(tmp.take(0, id, {}, back, e) && back.live.ids == older.live.ids && back.live.gdn == older.live.gdn &&
                      back.checkpoints.size() == older.checkpoints.size() && tmp.put(older, id, e), "temporary: it reads back in full");
            w.fault = {};
            there = past = false;
            check(tmp.put(grown, id, e, nullptr, w) && there && past && tmp.size() == 1 && !tmp.budget().over() && tmp.take(0, id, {}, back, e) &&
                      back.live.ids == grown.live.ids, "temporary: past its cap only for the write, then the grown one alone");
        }
        {
            const fs::path at = croot / "disk";
            ConversationSpill t;
            check(t.open(at, 64 * MiB, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "disk: another entry and the older copy");
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
            const uint64_t file = need + MiB, tables = 4096;
            uint64_t room = 0;
            bool readable = true, there = false;
            t.tier_disk_probe = [&](uint64_t& out) { out = room; return readable; };
            SessionWriteOptions w;
            w.progress = [&](uint64_t, uint64_t) { there = t.best(prompt, {}, true).tokens == 5; };
            auto again = [&] {
                for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] == 1) t.drop(k);
                return t.put(older, id, e) && t.size() == 2;
            };
            room = file + tables;
            w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            check(!t.put(grown, id, e, nullptr, w) && t.size() == 2 && t.best(prompt, {}, true).tokens == 5 && t.budget().reserved == 0,
                  "disk: it fills after the question: the write fails, the older one stays");
            w.fault = {};
            check(t.put(grown, id, e, nullptr, w) && there && t.size() == 2, "disk: room for both: it stays until the write is done");
            check(again(), "disk: again");
            room = file;
            check(t.put(grown, id, e, nullptr, w) && !there && t.size() == 2 && t.best(prompt, {}, true).tokens == 4,
                  "disk: room for one: the older one goes first, no other entry, and the write succeeds");
            check(again(), "disk: again");
            room = file;
            w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            check(!t.put(grown, id, e, nullptr, w) && t.size() == 1 && t.best(prompt, {}, true).tokens == 0 && t.budget().reserved == 0,
                  "disk: it went first and the write fails: both are gone, as before");
            for (const bool known : {true, false}) {
                readable = known;
                room = 0;
                check(again(), "disk: again");
                there = false;
                check(t.can_put(t.states(grown), need, e) && !t.put(grown, id, e, nullptr, w) && there && t.size() == 2 &&
                          t.best(prompt, {}, true).tokens == 5 && t.budget().reserved == 0,
                      "disk: too little even without it, or free space unknown: a failed write leaves the older one");
                w.fault = {};
                check(t.put(grown, id, e, nullptr, w) && there && t.size() == 2 && t.best(prompt, {}, true).tokens == 4,
                      "disk: ...and never a refusal: a write that succeeds replaces it");
                w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            }
            readable = true;
            for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] == 1) t.drop(k);
            check(t.put(older, id, e) && t.put(img({700, 1}, {}), id, e) && t.size() == 3, "disk: the older copy and one more");
            bool nested = false, both = false, first_gone = false, kept_older = false;
            SessionWriteOptions in, in2;
            in.progress = [&](uint64_t, uint64_t) { first_gone = t.best(std::vector<int32_t>{700, 1, 5}, {}, true).tokens == 0; };
            in2.progress = [&](uint64_t, uint64_t) { kept_older = t.best(prompt, {}, true).tokens == 5; };
            w.fault = {};
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                room = 2 * file - MiB / 2;
                std::string e2;
                both = t.put(img({700, 1, 2}, {}), id, e2, nullptr, in) && first_gone && t.best(prompt, {}, true).tokens == 5;
                both = both && t.put(twin, id, e2, nullptr, in2) && kept_older && t.size() == 3;
            };
            room = UINT64_MAX / 2;
            const bool ok = t.put(grown, id, e, nullptr, w);
            check(ok && nested && both, "disk: a write under way counts, and what it replaces is not sent first by another");
            t.close();
        }
        {
            ConversationSpill t;
            check(t.open(croot / "marks", 11 * MiB / 2, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "marks: another entry and the older copy");
            t.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
            auto none = [&] { for (size_t k = 0; k < t.size(); ++k) if (t.entry(k).leaving) return false; return t.budget().reserved == 0; };
            const std::vector<int32_t> rest = {500, 1, 5};
            bool nested = false, inner = false;
            SessionWriteOptions w, bad;
            bad.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                std::string e2;
                inner = !t.put(twin, id, e2, nullptr, bad) && t.best(prompt, {}, true).tokens == 5;
                inner = inner && t.put(img({700, 1}, {}), id, e2) && t.best(rest, {}, true).tokens == 2 && t.size() == 3;
            };
            check(t.put(grown, id, e, nullptr, w) && inner && t.size() == 3 && t.best(rest, {}, true).tokens == 2 && none(),
                  "marks: a second write that fails leaves the first one's mark: no other entry goes");
            for (size_t k = t.size(); k-- > 0;) if (t.entry(k).live.ids[0] != 500) t.drop(k);
            check(t.put(older, id, e) && t.size() == 2, "marks: again");
            nested = false;
            w.fault = bad.fault;
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                std::string e2;
                inner = t.put(img({700, 1}, {}), id, e2);
            };
            check(!t.put(grown, id, e, nullptr, w) && inner && t.size() == 3 && t.best(prompt, {}, true).tokens == 5 && none(),
                  "marks: a write that replaces nothing marks nothing, and one that fails takes its marks back");
            t.close();
        }
        sp.close();
        fs::remove_all(croot, ec);
    }
    {   // Q4-73 (#8357 / #12412 / #9521): put_sources streams K/V without a host copy and guard() shields restore victims
        auto pattern = [](size_t n, uint8_t seed) {
            ConversationBuffer b;
            b.resize(n);
            b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
                for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
                return true;
            });
            return b;
        };
        SavedConversation full;
        for (size_t i = 0; i < full.geometry.size(); ++i) full.geometry[i] = int64_t(100 + i);
        full.layer_lo = 0; full.layer_hi = 48;
        full.cvec = true;
        full.live.ids = {7, 8, 9, 10, 11};
        full.live.gdn.assign(1 << 16, 3);
        ConversationCheckpoint ck;
        ck.ids = {7, 8, 9};
        ck.gdn.assign(1 << 16, 4);
        full.checkpoints.push_back(ck);
        for (int layer = 0; layer < 2; ++layer) {
            ConversationKv kv;
            kv.format = 2; kv.cells = 1024; kv.heads = 2; kv.head_dim = 256; kv.page_size = 64; kv.pooled_rows = 0; kv.idx_dim = 128;
            kv.k = pattern(layer == 0 ? (17u << 20) + 5 : 4096, uint8_t(layer));
            kv.v = pattern(4096 + layer, uint8_t(layer + 10));
            kv.k_scale = pattern(512, uint8_t(layer + 20));
            kv.v_scale = pattern(512, uint8_t(layer + 30));
            full.kv.push_back(std::move(kv));
        }
        SavedConversation meta = full;
        meta.kv.clear();
        std::vector<SessionKvSource> sources;
        for (const auto& k : full.kv) {
            SessionKvSource s;
            s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
            s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
            const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (size_t i = 0; i < 5; ++i) s.sizes[i] = parts[i]->size();
            s.read = [parts](size_t part, size_t offset, void* dst, size_t n) { return parts[part]->read(dst, offset, n); };
            sources.push_back(std::move(s));
        }
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-stream-" + std::to_string(std::random_device{}()));
        fs::remove_all(sroot, ec);
        const SessionFileIdentity id{0x5a, 3};
        std::string err;
        ConversationSpill sp;
        check(sp.open(sroot, uint64_t(256) << 20, err), "stream: open");
        uint64_t s1 = 0, s2 = 0;
        check(!sp.put_sources(full, sources, id, err, &s1), "stream: meta that still carries K/V is refused");
        check(sp.put_sources(meta, sources, id, err, &s1) && s1 != 0 && sp.size() == 1, "stream: written from the sources");
        const auto m = sp.best(std::vector<int32_t>{7, 8, 9, 10, 11, 12}, {}, true);
        check(m.tokens == 5 && m.live && m.serial == s1, "stream: found by its live tokens");
        check(sp.best(std::vector<int32_t>{7, 8, 9, 99}, {}, true).tokens == 3, "stream: its checkpoint is listed too");
        const uint64_t streamed_bytes = sp.find(s1)->bytes;
        SavedConversation back;
        check(sp.take_serial(s1, id, {}, back, err), "stream: read back");
        bool same_kv = back.kv.size() == full.kv.size();
        for (size_t l = 0; same_kv && l < full.kv.size(); ++l) {
            const auto& a = full.kv[l]; const auto& b2 = back.kv[l];
            same_kv = a.k.size() == b2.k.size() && a.v.size() == b2.v.size() && a.cells == b2.cells;
            std::vector<uint8_t> x(a.k.size()), y(b2.k.size());
            same_kv = same_kv && a.k.read(x.data(), 0, x.size()) && b2.k.read(y.data(), 0, y.size()) && x == y;
        }
        check(same_kv && back.live.ids == full.live.ids && back.live.gdn == full.live.gdn &&
              back.checkpoints.size() == 1 && back.checkpoints[0].ids == ck.ids, "stream: byte for byte what was streamed");
        check(sp.put(full, id, err, &s2) && sp.find(s2)->bytes == streamed_bytes, "stream: same file size as put()");
        auto broken = sources;
        broken[1].read = [](size_t, size_t, void*, size_t) { return false; };
        const size_t before = sp.size();
        check(!sp.put_sources(meta, broken, id, err) && sp.size() == before, "stream: a failing source lists nothing");
        auto throwing = sources;
        throwing[0].read = [](size_t, size_t, void*, size_t) -> bool { throw std::runtime_error("source gone"); };
        const uint64_t used_before = sp.bytes();
        bool threw = false;
        try { (void) sp.put_sources(meta, throwing, id, err); } catch (const std::runtime_error&) { threw = true; }
        check(threw && sp.budget().reserved == 0 && sp.bytes() == used_before && sp.size() == before,
              "stream: a throw rolls the reservation and the file back");
        sp.close();
        fs::remove_all(sroot, ec);

        auto image = [](int32_t first) {
            SavedConversation s;
            s.live.ids = {first, first + 1, first + 2};
            s.live.gdn.assign(size_t(6) << 20, uint8_t(first));
            s.cvec = true;
            return s;
        };
        const fs::path gr2 = fs::temp_directory_path() / ("strata-spill-rguard-" + std::to_string(std::random_device{}()));
        fs::remove_all(gr2, ec);
        ConversationSpill spg;
        check(spg.open(gr2, uint64_t(16) << 20, err), "rguard: open");
        uint64_t g1 = 0, g2 = 0, g3 = 0;
        check(spg.put(image(10), id, err, &g1) && spg.put(image(20), id, err, &g2) && spg.size() == 2, "rguard: two entries");
        spg.guard(g1);
        check(spg.put(image(30), id, err, &g3) && spg.find(g1) && !spg.find(g2) && spg.find(g3), "rguard: other entry evicted");
        spg.guard(0);
        spg.close();
        fs::remove_all(gr2, ec);
    }
#endif
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
