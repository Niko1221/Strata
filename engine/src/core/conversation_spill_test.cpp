// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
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
}  // namespace

int main() {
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
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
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
                check(!s.take_serial(m.serial, A, tight, back, e3, &ram_short) && ram_short && back.live.ids.empty(),
                      "RAM refusal: no read, reported as short of RAM");
                check(s.size() == 3 && s.find(m.serial), "RAM refusal: the entry stays");
            }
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
#ifdef STRATA_WITH_LOOP
#define SPILL_CHAIN(...) 0, __VA_ARGS__
#else
#define SPILL_CHAIN(...) __VA_ARGS__
#endif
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
            auto done = w.take_done();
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
                check(!sp.take_serial(m.serial, id, tight, back, te, &ram_short) && ram_short && back.live.ids.empty(),
                      "temporary tier RAM refusal: no read, reported as short of RAM");
                check(sp.find(m.serial).has_value() && sp.size() == 6, "temporary tier RAM refusal: entry stays");
            }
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
        // the grown one re-rendered the older one's last reply: it supersedes it through its checkpoints only
        const SavedConversation older = img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}});
        const SavedConversation grown = img({1, 2, 3, 20, 30, 901}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
        const std::vector<int32_t> prompt = {1, 2, 3, 20, 900, 5}, other = {500, 501, 5};
        const uint64_t need = grown.bytes(), theirs = older.bytes();
        check(sp.put(older, id, e) && cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})) && cache.size() == 2,
              "commit: the older copy in RAM and on the tier, another conversation in RAM");
        const uint64_t first = cache.serial_at(0);
        SessionWriteOptions wo;
        uint64_t ram = UINT64_MAX / 2;
        bool takes = false;   // whether the cost rule sends it to the tier
        sp.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
        // the steps of generate.cpp's park_source, on `ram` free bytes; true: the snapshot is saved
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
        auto kept = [&] {   // both older copies, the one in RAM where it was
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
        for (const bool tight : {false, true}) {   // a park that has a slot, and RAM, only without the older copy: nothing else goes for it
            ConversationCache c2(64 * MiB, 2);
            std::swap(cache, c2);
            check(cache.put(SavedConversation(older)) && cache.put(img({500, 501}, {})), "commit: a full cache");
            ram = tight ? need - 1 : UINT64_MAX / 2;
            check(save(false) && made_way == (tight ? 1 : 0) && cache.evictions() == 0 && cache.size() == 2 && cache.best(other, {}, true).tokens == 2 &&
                  cache.best(prompt, {}, true).tokens == 4, "commit: a park RAM takes replaces the older copy and evicts nothing, as before");
        }
        {   // a tier too small for the older entry and the grown one: it passes its cap for the time of the write
            ConversationSpill one;
            check(one.open(croot / "one", 5 * MiB / 2, e, nullptr, &id) && one.put(older, id, e), "replace: a tier for one");
            wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
            check(!one.put(grown, id, e, nullptr, wo) && one.best(prompt, {}, true).tokens == 5 && one.budget().reserved == 0,
                  "replace: a failed write leaves the older entry");
            one.close();
            {   // on the disk too, whole: what the next engine finds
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
            std::vector<int32_t> big(1 << 19, 9);   // 2 MiB of token ids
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
        {   // the same on the default temporary tier, full with the older entry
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
        {   // the disk and the older entry: there until the grown one is, where the disk has room for both
            const fs::path at = croot / "disk";
            ConversationSpill t;
            check(t.open(at, 64 * MiB, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "disk: another entry and the older copy");
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});   // replaces it too
            const uint64_t file = need + MiB, tables = 4096;   // what put() asks for: the file, and less than `tables` for its index
            uint64_t room = 0;
            bool readable = true, there = false;
            t.tier_disk_probe = [&](uint64_t& out) { out = room; return readable; };
            SessionWriteOptions w;
            w.progress = [&](uint64_t, uint64_t) { there = t.best(prompt, {}, true).tokens == 5; };
            auto again = [&] {   // the older copy alone beside the other entry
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
            room = file;   // the file, not its index
            check(t.put(grown, id, e, nullptr, w) && !there && t.size() == 2 && t.best(prompt, {}, true).tokens == 4,
                  "disk: room for one: the older one goes first, no other entry, and the write succeeds");
            check(again(), "disk: again");
            room = file;
            w.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };
            check(!t.put(grown, id, e, nullptr, w) && t.size() == 1 && t.best(prompt, {}, true).tokens == 0 && t.budget().reserved == 0,
                  "disk: it went first and the write fails: both are gone, as before");
            for (const bool known : {true, false}) {   // deleting it would not make the room, or nobody knows: it stays, the write decides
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
            // a second write while the first one is under way
            check(t.put(older, id, e) && t.put(img({700, 1}, {}), id, e) && t.size() == 3, "disk: the older copy and one more");
            bool nested = false, both = false, first_gone = false, kept_older = false;
            SessionWriteOptions in, in2;
            in.progress = [&](uint64_t, uint64_t) { first_gone = t.best(std::vector<int32_t>{700, 1, 5}, {}, true).tokens == 0; };
            in2.progress = [&](uint64_t, uint64_t) { kept_older = t.best(prompt, {}, true).tokens == 5; };
            w.fault = {};
            w.progress = [&](uint64_t, uint64_t) {
                if (nested) return;
                nested = true;
                room = 2 * file - MiB / 2;   // enough for one more, but beside the write under way only without what it replaces
                std::string e2;
                both = t.put(img({700, 1, 2}, {}), id, e2, nullptr, in) && first_gone && t.best(prompt, {}, true).tokens == 5;
                both = both && t.put(twin, id, e2, nullptr, in2) && kept_older && t.size() == 3;
            };
            room = UINT64_MAX / 2;
            const bool ok = t.put(grown, id, e, nullptr, w);
            check(ok && nested && both, "disk: a write under way counts, and what it replaces is not sent first by another");
            t.close();
        }
        {   // two writes at once and the older entry: it is leaving until the last of them has ended
            ConversationSpill t;
            check(t.open(croot / "marks", 11 * MiB / 2, e, nullptr, &id) && t.put(img({500, 1}, {}), id, e) && t.put(older, id, e), "marks: another entry and the older copy");
            t.tier_disk_probe = [](uint64_t& out) { out = UINT64_MAX / 2; return true; };
            const SavedConversation twin = img({1, 2, 3, 20, 30, 902}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});   // replaces it too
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
                // a third conversation: it fits beside the write under way only while the older entry does not count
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
                inner = t.put(img({700, 1}, {}), id, e2);   // replaces nothing
            };
            check(!t.put(grown, id, e, nullptr, w) && inner && t.size() == 3 && t.best(prompt, {}, true).tokens == 5 && none(),
                  "marks: a write that replaces nothing marks nothing, and one that fails takes its marks back");
            t.close();
        }
        sp.close();
        fs::remove_all(croot, ec);
    }
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
