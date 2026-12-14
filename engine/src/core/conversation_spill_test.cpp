// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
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
            w.wait_idle();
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
    {
        const SessionFileIdentity id{29, 1};
        ConversationSpill spill;
        std::string error;
        const std::vector<SessionKvSource> no_layers;
        auto image = [](int32_t token) {
            SavedConversation snapshot;
            snapshot.live.ids = {token};
            snapshot.live.gdn.resize(1u << 20, static_cast<uint8_t>(token));
            return snapshot;
        };
        check(spill.open(root / "root-lru", 16u << 20, error, nullptr, &id), "open a small root pool");
        check(spill.put(image(7), id, error) &&
              spill.put_stream(image(11), no_layers, id, error, true) &&
              spill.put_stream(image(13), no_layers, id, error, true),
              "ordinary entry and two roots fit in the small tier");
        const auto recent = spill.best(std::vector<int32_t>{11, 0}, {}, true);
        SavedConversation restored;
        check(spill.take_serial(recent.serial, id, {}, restored, error), "touch the oldest root");
        check(spill.put_stream(image(17), no_layers, id, error, true), "a third root makes room in the root pool");
        check(spill.best(std::vector<int32_t>{7, 0}, {}, true).tokens == 1 &&
              spill.best(std::vector<int32_t>{11, 0}, {}, true).serial == recent.serial &&
              spill.best(std::vector<int32_t>{13, 0}, {}, true).tokens == 0 &&
              spill.best(std::vector<int32_t>{17, 0}, {}, true).tokens == 1,
              "root quota evicts the least recently used root and keeps the ordinary entry");
        spill.close();
        check(spill.open(root / "root-lru", 16u << 20, error, nullptr, &id, nullptr, UINT64_MAX),
              "reopen with a disk floor that prevents new reservations");
        check(!spill.put_stream(image(19), no_layers, id, error, true) && error == "no room in the SSD tier" &&
              spill.best(std::vector<int32_t>{7, 0}, {}, true).tokens == 1,
              "a root refused by the disk floor leaves the ordinary entry available");
    }
    if (sizeof(size_t) >= sizeof(uint64_t)) {
        const SessionFileIdentity id{30, 1};
        ConversationSpill spill;
        std::string error;
        SavedConversation snapshot;
        snapshot.live.ids.resize(1u << 20, 1);
        std::vector<SessionKvSource> layers(1);
        const uint64_t logical_bytes = 11837 * (GiB / 1024);  // about 11.56 GiB
        layers.front().sizes[0] = static_cast<size_t>(logical_bytes);
        bool accepted = false;
        const auto fail_write = [&](const char* step) {
            if (std::strcmp(step, "write") != 0) return 0;
            accepted = spill.budget().reserved >= logical_bytes;
            return ENOSPC;
        };
        check(spill.open(root / "root-1m", 128 * GiB, error) &&
              !spill.put_stream(snapshot, layers, id, error, true, fail_write) && accepted,
              "a 1M root reserves its logical size and reaches the writer");
        check(spill.budget().reserved == 0 && spill.bytes() == 0 && spill.size() == 0,
              "a failed 1M root write releases its reservation");
        spill.close();
        accepted = false;
        check(spill.open(root / "root-small", 32 * GiB, error) &&
              !spill.put_stream(snapshot, layers, id, error, true, fail_write) && !accepted &&
              error == "snapshot exceeds its SSD quota",
              "the same root exceeds the fractional cap of a 32 GiB tier");
    }
#ifdef STRATA_SESSION_OPENZL
    {
        const auto directory = root / "mixed-codecs";
        const SessionFileIdentity id{23, 1};
        ConversationSpill spill;
        SavedConversation raw, compressed, restored;
        raw.live.ids = {7, 8, 9};
        raw.live.gdn.assign(1u << 20, 10);
        compressed.live.ids.assign(4096, 22);
        compressed.live.gdn.assign(1u << 20, 50);
        std::string error;
        uint64_t raw_serial = 0, compressed_serial = 0;
        setenv("STRATA_SESSION_COMPRESS", "off", 1);
        check(spill.open(directory, 10u << 20, error, nullptr, &id) &&
              spill.put(raw, id, error, &raw_serial), "commit uncompressed V1 to a persistent spill");
        setenv("STRATA_SESSION_COMPRESS", "openzl", 1);
        check(spill.put(compressed, id, error, &compressed_serial), "commit OpenZL V1 to the same persistent spill");
        const auto small = spill.find(compressed_serial);
        check(small && small->bytes < compressed.live.ids.size(), "spill budget uses compressed bytes");
        unsetenv("STRATA_SESSION_COMPRESS");
        spill.close();
        size_t adopted = 0;
        check(spill.open(directory, 10u << 20, error, nullptr, &id, &adopted) && adopted == 2,
              "restart adopts both formats even when the index exceeds compressed size");
        check(spill.take_serial(raw_serial, id, {}, restored, error) && restored.live.gdn == raw.live.gdn &&
              spill.take_serial(compressed_serial, id, {}, restored, error) &&
              restored.live.ids == compressed.live.ids && restored.live.gdn == compressed.live.gdn,
              "spill reads both formats byte-exact with compression off");
    }
#endif
#ifdef STRATA_SESSION_SHA256
    {
        const auto directory = root / "concurrent-prefix";
        SessionFileIdentity id{32, 1};
        id.manifest = session_sha256("concurrent-prefix", 17);
        ConversationSpill spill;
        std::string error;
        SavedConversation initial, unrelated;
        initial.live.ids.resize(4096, 1);
        unrelated.live.ids.resize(2048, 2);
        uint64_t unrelated_serial = 0;
        check(spill.open(directory, 64u << 20, error, nullptr, &id) &&
              spill.put(initial, id, error) &&
              spill.put(unrelated, id, error, &unrelated_serial), "seed two indexed prefixes");

        SavedConversation longer = initial;
        longer.checkpoints.push_back(initial.live);
        longer.live.ids.push_back(2);
        // Pause token conversion during hashing so the writer can change the indexed lengths.
        struct Token {
            int32_t value = 0;
            std::function<void()> on_read;
            operator int32_t() const {
                if (on_read) on_read();
                return value;
            }
        };
        std::vector<Token> prompt;
        for (int32_t id : longer.live.ids) prompt.push_back({id, {}});
        prompt.push_back({3, {}});
        std::promise<void> hashing, resume;
        auto started = hashing.get_future();
        auto proceed = resume.get_future();
        std::once_flag pause_once;
        prompt.front().on_read = [&] {
            std::call_once(pause_once, [&] {
                hashing.set_value();
                proceed.wait();
            });
        };
        auto lookup = std::async(std::launch::async, [&] { return spill.best(prompt, {}, true); });
        const auto timeout = std::chrono::seconds(5);
        const bool paused = started.wait_for(timeout) == std::future_status::ready;
        uint64_t longer_serial = 0;
        auto writer = std::async(std::launch::async, [&] {
            std::string write_error;
            return spill.drop_serial(unrelated_serial) && spill.put(longer, id, write_error, &longer_serial);
        });
        const bool wrote_during_lookup = writer.wait_for(timeout) == std::future_status::ready;
        resume.set_value();
        const bool updated = writer.get();
        check(paused && wrote_during_lookup && updated, "index update completes while a lookup hashes tokens");
        const auto match = lookup.get();
        check(match.tokens == static_cast<int64_t>(longer.live.ids.size()) &&
              match.serial == longer_serial && match.live, "lookup includes a longer prefix added while it was hashing");
    }
    {
        const auto directory = root / "durable";
        SessionFileIdentity strong{};
        strong.manifest = session_sha256("manifest", 8);
        std::memcpy(&strong.model, strong.manifest.data(), 8);
        std::memcpy(&strong.config, strong.manifest.data() + 8, 8);
        std::string error;
        ConversationSpill store;
        const uint64_t legacy_fingerprint = 0xa1;
        SpillNamespace legacy;
        check(legacy.open(directory, error, nullptr, &legacy_fingerprint), "open legacy namespace for rollback");
        const auto legacy_file = legacy.file_for(1);
        touch(legacy_file);
        legacy.close();
        check(store.open(directory, 64u << 20, error, nullptr, &strong) && fs::exists(legacy_file),
              "strong namespace leaves the legacy cache available for rollback");
        SavedConversation old;
        old.cvec = false;
        old.live.ids = {1, 2, 3};
        old.live.imgs = {{1, 40}};
        old.live.gdn.resize(1 << 20, 7);
        const std::vector<SessionKvSource> no_layers;
        check(store.put_stream(old, no_layers, strong, error, true), "commit prefix-only root");
        SavedConversation longer = old;
        longer.checkpoints.push_back(old.live);
        longer.live.ids.push_back(4);
        check(!store.put_stream(longer, no_layers, strong, error, false,
            [](const char* step) { return std::strcmp(step, "index") == 0 ? ENOSPC : 0; }),
            "ENOSPC between snapshot rename and index commit");
        const std::vector<int32_t> prompt{1, 2, 3, 4, 5};
        const auto root_hit = store.best(prompt, old.live.imgs, false);
        check(root_hit.tokens == 3 && store.find(root_hit.serial)->root, "failed replacement preserves root");
        check(store.best(prompt, {{1, 41}}, false).tokens == 0, "picture key is part of the digest");
        check(store.best(prompt, old.live.imgs, true).tokens == 0, "control mode is part of the digest");
        check(store.put(longer, strong, error), "commit longer snapshot");
        check(store.best(std::vector<int32_t>{1, 2, 3, 5}, old.live.imgs, false).serial == root_hit.serial,
              "an equal prefix prefers the smaller root file");
        SessionReadLimits refusal;
        refusal.admit = [](uint64_t, std::string&) { return false; };
        SavedConversation out;
        check(!store.take_serial(root_hit.serial, strong, refusal, out, error) && store.find(root_hit.serial),
              "transient RAM refusal preserves a committed file");
        refusal = {};
        refusal.cancelled = [] { return true; };
        check(!store.take_serial(root_hit.serial, strong, refusal, out, error) && store.find(root_hit.serial),
              "read cancellation preserves a committed file");
        const auto ns = store.dir();
        const auto root_file = store.find(root_hit.serial)->file;
        SavedConversation collision = old;
        collision.live.ids[0] = 91;
        uint64_t collision_serial = 0;
        check(store.put(collision, strong, error, &collision_serial), "commit a distinct prefix");
        const auto collision_file = store.find(collision_serial)->file;
        auto collision_index = collision_file;
        collision_index.replace_extension(".meta");
        {
            std::ifstream input(collision_index, std::ios::binary);
            std::string index((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            const auto key = store.find(root_hit.serial)->keys.front();
            std::memcpy(index.data() + index.size() - sizeof(key) - 8, key.data(), sizeof(key));
            const uint64_t checksum = session_hash64(index.data(), index.size() - 8, 0);
            std::memcpy(index.data() + index.size() - 8, &checksum, 8);
            check(session_publish_index(collision_index.string(), index), "inject a checksummed sidecar hash collision");
        }
        touch(ns / "conv-11000.session");
        touch(ns / ".conv-11000.session.writing");
        store.close();
        check(store.best(prompt, old.live.imgs, false).tokens == 0 && store.budget().used == 0,
              "closed store releases its in-memory prefix index and accounting");
        SessionFileIdentity other = strong;
        other.manifest.back() ^= 1;
        size_t adopted = 0;
        check(store.open(directory, 64u << 20, error, nullptr, &other, &adopted) &&
              adopted == 0 && fs::exists(root_file),
              "another deployment scope finds no entries and keeps the first scope on disk");
        store.close();
        check(legacy.open(directory, error, nullptr, &legacy_fingerprint) && fs::exists(root_file),
              "legacy cleanup leaves strong namespaces on disk");
        legacy.close();
        check(store.open(directory, 64u << 20, error, nullptr, &strong, &adopted) && adopted == 2 &&
              !fs::exists(ns / "conv-11000.session") && !fs::exists(ns / ".conv-11000.session.writing"),
              "restart removes uncommitted snapshot and temporary file");
        check(!fs::exists(collision_file) && !fs::exists(collision_index), "restart rejects a forged prefix index");
        check(store.take_serial(root_hit.serial, strong, {}, out, error), "root reads after restart");
        // A legitimate V1 file with a different prefix can otherwise have
        // identical size and manifest. Its IDs still must match the index.
        auto impostor = old;
        impostor.live.ids[0] = 9;
        size_t bytes = 0;
        check(session_file_write(root_file.string(), impostor, strong, bytes, error), "simulate an index/file mismatch");
        check(!store.take_serial(root_hit.serial, strong, {}, out, error) &&
              out.live.ids == old.live.ids && !store.find(root_hit.serial),
              "full token comparison isolates the substituted V1 file");
        const auto hit = store.best(prompt, old.live.imgs, false);
        const auto f = store.find(hit.serial)->file;
        fs::resize_file(f, fs::file_size(f) - 1);
        check(!store.take_serial(hit.serial, strong, {}, out, error) && !store.find(hit.serial),
              "truncated V1 file is removed from the index");
        store.close();

        check(store.open(directory, 5u << 20, error, nullptr, &strong), "open tier with room for one generation");
        SavedConversation a, b;
        a.live.ids = {80, 81};
        a.live.gdn.resize(3u << 20);
        b.live.ids = {90, 91};
        b.live.gdn.resize(3u << 20);
        uint64_t serial = 0;
        check(store.put(a, strong, error, &serial), "commit a generation for the reader");
        std::mutex mu;
        std::condition_variable cv;
        bool reading = false, release = false, ok = false;
        SessionReadLimits pause;
        pause.admit = [&](uint64_t, std::string&) {
            std::unique_lock<std::mutex> lock(mu);
            reading = true;
            cv.notify_one();
            cv.wait(lock, [&] { return release; });
            return true;
        };
        std::thread reader([&] {
            std::string why;
            ok = store.take_serial(serial, strong, pause, out, why);
        });
        {
            std::unique_lock<std::mutex> lock(mu);
            check(cv.wait_for(lock, std::chrono::seconds(2), [&] { return reading; }), "reader reaches admitted file");
        }
        check(!store.put(b, strong, error) && store.find(serial) && store.budget().reserved == 0,
              "LRU cannot evict an in-flight reader");
        {
            std::lock_guard<std::mutex> lock(mu);
            release = true;
        }
        cv.notify_one();
        reader.join();
        check(ok && out.live.ids == a.live.ids && store.put(b, strong, error) && !store.find(serial),
              "LRU can evict the generation after the read completes");
        store.close();
    }
#endif
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
