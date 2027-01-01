// A second codec, deliberately without conversation_cache.hpp, session_file
// linkage, a GPU or a language model. Its entire state is six 32-bit words.
#include "strata/core/snapshot_store.hpp"

#include <array>
#include <fstream>
#include <future>
#include <stdexcept>

namespace {
using namespace strata::core;
namespace fs = std::filesystem;
struct Counter {
    int32_t first, second;
    std::array<int32_t, 4> hidden;
    bool operator==(const Counter&) const = default;
};
struct CounterProvider {
    static constexpr uint64_t format_id = 17;
    using Image = Counter;
    struct ReadLimits {
        bool refuse = false;
        std::function<void()> during{};
    };
    struct WriteOptions { bool throws = false, miscount = false; std::function<void()> during{}; };

    static SnapshotIndex index(const Counter& c) {
        SnapshotIndex s;
        s.live.ids = {c.first, c.second};
        s.checkpoints.push_back({{c.first}, {}});
        return s;
    }
    static inline bool fail_compare = false;
    static bool matches(const Counter& c, const SnapshotIndex& s) {
        if (fail_compare) throw std::bad_alloc();
        return index(c) == s;
    }
    static size_t resident_bytes(const Counter&) { return sizeof(Counter); }
    static uint64_t encoded_bytes(const Counter&, const WriteOptions&) { return sizeof(Counter) + 2 * sizeof(uint64_t); }
    static bool write(const std::string& path, const Counter& c, SessionFileIdentity id, size_t& n,
                      std::string&, WriteOptions opt, SessionStatus* status) {
        SnapshotPublication txn(snapshot_path(path), *status);
        auto* out = txn.open();
        if (!out || std::fwrite(&id.model, sizeof id.model, 1, out) != 1 ||
                    std::fwrite(&id.config, sizeof id.config, 1, out) != 1) return false;
        if (opt.throws) throw std::runtime_error("interrupted");
        if (std::fwrite(&c, sizeof c, 1, out) != 1 || !txn.commit()) return false;
        if (opt.during) opt.during();
        n = encoded_bytes(c, opt) + opt.miscount;
        return true;
    }
    static bool read(const std::string& path, SessionFileIdentity id, Counter& c, size_t& n,
                     std::string&, ReadLimits limits, SessionStatus* status) {
        if (limits.during) limits.during();
        if (limits.refuse) {
            status->error = SessionError::memory;
            return false;
        }
        std::ifstream in(snapshot_path(path), std::ios::binary);
        SessionFileIdentity got{};
        in.read(reinterpret_cast<char*>(&got.model), sizeof got.model);
        in.read(reinterpret_cast<char*>(&got.config), sizeof got.config);
        in.read(reinterpret_cast<char*>(&c), sizeof c);
        n = encoded_bytes(c, {});
        if (in && got.model == id.model && got.config == id.config) return true;
        status->error = SessionError::invalid;
        return false;
    }
};
struct OtherProvider : CounterProvider {
    static constexpr uint64_t format_id = 18;
    static SnapshotIndex index(const Counter& c) {
        auto s = CounterProvider::index(c);
        s.live.ids.resize(128, c.second); // implicit repeated tokens, more than the payload's byte count
        return s;
    }
    static bool matches(const Counter& c, const SnapshotIndex& s) { return index(c) == s; }
};

void check(bool success, const char* why) {
    if (!success) throw std::runtime_error(why);
}

void quota_failure(const fs::path& root) {
    const SessionFileIdentity id{3, 99};
    const Counter a{1, 2, {}}, b{3, 4, {}}, c{5, 6, {}}, d{7, 8, {}};
    SnapshotStore<CounterProvider> store;
    std::string error;
    uint64_t first = 0;
    // Transient files are small, but each writer still reserves its scratch
    // allowance. Two reservations cannot fit even if all files are removed.
    check(store.open(root, (1u << 20) + 1024, error) && store.put(a, id, error, &first), "transient seed");
    bool nested = false;
    CounterProvider::WriteOptions options;
    options.during = [&] {
        nested = true;
        const auto before = store.budget();
        check(before.reserved && !store.put(c, id, error) && store.find(first) &&
              store.bytes() == before.used && store.budget().reserved == before.reserved,
              "in-flight transient reservation prevents unnecessary eviction");
    };
    check(store.put(b, id, error, nullptr, options) && nested && store.size() == 2 && !store.budget().reserved,
          "transient writer completes with the old entry still present");
    store.close();
#ifndef _WIN32
    if (::geteuid() == 0) return;
    check(store.open(root, 4096, error, nullptr, &id) && store.put(a, id, error, &first), "persistent seed");
    const auto one = store.bytes();
    store.close();
    uint64_t second = 0, third = 0;
    check(store.open(root, 3 * one, error, nullptr, &id) && store.put(b, id, error, &second) &&
          store.put(c, id, error, &third), "fill the persistent tier");
    const auto dir = store.find(first)->file.parent_path();
    const auto saved = fs::status(dir).permissions();
    const auto evicted = store.evicted();
    fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec);
    const bool wrote = store.put(d, id, error);
    fs::permissions(dir, saved);
    check(!wrote && store.size() == 3 && store.bytes() == 3 * one && !store.budget().reserved &&
          store.evicted() == evicted && store.find(first) && store.find(second) && store.find(third),
          "denied eviction keeps the visible entries");
    Counter actual{};
    check(store.take_serial(first, id, {}, actual, error) && actual == a &&
          store.put(d, id, error) && store.find(first) && !store.find(second) && store.find(third) &&
          store.evicted() == evicted + 1 && store.bytes() == 3 * one, "recovery evicts only the LRU");
    store.close();
    check(store.open(root, 3 * one, error, nullptr, &id) && store.size() == 3, "restart after denied unlink");
    auto meta = store.find(first)->file;
    meta.replace_extension(".meta");
    store.close();
    fs::permissions(meta, fs::perms::none);
    const bool opened = store.open(root, 3 * one, error, nullptr, &id);
    check(!opened && fs::exists(meta), "unreadable index must not destroy a persistent entry");
    fs::permissions(meta, fs::perms::owner_read | fs::perms::owner_write);
    check(store.open(root, 3 * one, error, nullptr, &id) && store.size() == 3 && store.bytes() == 3 * one &&
          store.take_serial(first, id, {}, actual, error) && actual == a, "restart after transient index failure");

    // Crash leftovers may remain busy when the folder is inventoried.
    // Reserve their names before quota eviction, even if a later retry
    // happens to remove them. Don't treat unrelated files as serials.
    store.close();
    {
        const auto path = root / "resized";
        check(store.open(path, 4096, error, nullptr, &id) && store.put(a, id, error, &first), "seed before resizing");
        const auto file = store.find(first)->file;
        const auto folder = store.dir();
        const auto charge = store.bytes();
        store.close();
        const auto orphan = folder / "conv-2.meta.tmp";
        std::ofstream(orphan) << 'x';
        const auto mode = fs::status(folder).permissions();
        const auto readonly = fs::perms::owner_read | fs::perms::owner_exec;
        fs::permissions(folder, readonly);
        uint64_t retained = 0;
        const auto resize = [&](uint64_t bytes) {
            retained = bytes;
            fs::permissions(folder, mode);
            return kSpillMinCap;
        };
        const bool ok = store.open(path, 0, error, nullptr, &id, nullptr, {}, resize);
        fs::permissions(folder, mode);
        check(ok && retained == charge && store.find(first) && store.bytes() == charge + 1,
              "an orphan counts against the effective cap, not the initial free space");
        store.close();
        fs::resize_file(orphan, kSpillMinCap + 1);
        fs::permissions(folder, readonly);
        const bool over = store.open(path, 0, error, nullptr, &id, nullptr, {}, resize);
        fs::permissions(folder, mode);
        check(!over && fs::exists(file) && fs::exists(orphan), "an unpayable orphan must not cost a valid entry");
        fs::remove(orphan);
    }
    const SessionFileIdentity split{3, 99, 1};
    for (const char* leaf : {"conv-2.session", "conv-2.session.tmp", "conv-2.meta", "conv-2.meta.tmp"}) {
        const auto path = root / leaf;
        check(store.open(path, 4096, error, nullptr, &split) && store.put(a, split, error, &first), "seed crash case");
        const auto folder = store.dir();
        const auto charge = store.bytes();
        store.close();
        const char* leftovers[] = {leaf, "conv-7.other.tmp", "conv-08.meta.tmp", "conv-9.session.tmp.bak",
                                   "conv-18446744073709551615.meta.tmp", "conv-18446744073709551616.session.tmp"};
        for (const char* name : leftovers) std::ofstream(folder / name) << 'x';
        const auto mode = fs::status(folder).permissions();
        fs::permissions(folder, fs::perms::owner_read | fs::perms::owner_exec);
        const bool adopted = store.open(path, 2 * charge, error, nullptr, &split);
        fs::permissions(folder, mode);
        check(adopted && store.bytes() == charge + std::size(leftovers) && store.find(first),
              "busy orphans charged on restart");
        check(store.put(b, split, error, &second) && second == 3 && store.bytes() == 2 * charge &&
              !store.budget().reserved && store.take_serial(first, split, {}, actual, error) && actual == a,
              "skip a busy publication serial and reclaim only the orphan bytes");
        store.close();
    }
#endif
}

#ifndef _WIN32
struct Interrupted : CounterProvider {
    enum class Stage { normal, index, link, symlink };
    struct WriteOptions : CounterProvider::WriteOptions { Stage stage = Stage::normal; };
    static bool write(const std::string& path, const Counter& c, SessionFileIdentity id, size_t& n,
                      std::string& error, WriteOptions opt, SessionStatus* status) {
        if (!CounterProvider::write(path, c, id, n, error, opt, status)) return false;
        const auto file = snapshot_path(path);
        const auto dir = file.parent_path();
        switch (opt.stage) {
            case Stage::normal: return true;
            case Stage::index: {
                auto meta = file;
                SnapshotPublication tx(meta.replace_extension(".meta"), *status, true);
                check(tx.open(), "index temporary");
                fs::permissions(dir, fs::perms::none);
                return false;
            }
            case Stage::link:
                // linkat succeeded but unlinkat of the source failed.
                status->unremoved_temp = snapshot_utf8(file.filename()) + ".tmp";
                fs::create_hard_link(file, dir / status->unremoved_temp);
                fs::permissions(dir, fs::perms::none);
                return false;
            case Stage::symlink:
                fs::remove(file);
                fs::create_symlink(dir.parent_path() / "target", file);
                fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec);
                return false;
        }
        return false;
    }
};

void interrupted_cleanup(const fs::path& root) {
    if (::geteuid() == 0) return;
    const SessionFileIdentity id{3, 99};
    const Counter a{1, 2, {}};
    std::string error;
    SnapshotStore<Interrupted> store;
    check(store.open(root, 4096, error, nullptr, &id) && store.put(a, id, error), "seed interrupted write");
    const auto full = store.bytes();
    const auto dir = store.dir();
    const auto mode = fs::status(dir).permissions();
    const auto target = dir.parent_path() / "target";
    std::ofstream(target) << std::string(8192, 'x');
    using Stage = Interrupted::Stage;
    for (const auto stage : {Stage::index, Stage::link, Stage::symlink}) {
        store.clear();
        Interrupted::WriteOptions opt;
        opt.stage = stage;
        const bool wrote = store.put(a, id, error, nullptr, opt);
        fs::permissions(dir, mode);
        const auto charge = stage == Stage::index ? full : Interrupted::encoded_bytes(a, opt);
        check(!wrote && !store.size() && !store.budget().reserved && store.bytes() == charge,
              "charge each inaccessible backing file once, never its symlink target");
        check(store.put(a, id, error) && store.bytes() == full && fs::file_size(target) == 8192,
              "retry removes only the failed publication");
    }
}
#endif

void publication_failure(const fs::path& root) {
    const SessionFileIdentity id{3, 99};
    const Counter a{1, 2, {}};
    SnapshotStore<CounterProvider> store;
    std::string error;
    const auto perms = fs::status(root).permissions();
    const auto cache = root / fs::path(u8"快照") / "new";
    check(store.open(cache, 4096, error, nullptr, &id), "new private directory");
    check(fs::status(root).permissions() == perms, "caller permissions unchanged");
    const auto dir = store.dir();
#ifndef _WIN32
    const auto shared = fs::perms::group_all | fs::perms::others_all;
    for (auto p = dir; p != root; p = p.parent_path()) {
        check(p.has_parent_path() && p.parent_path() != p, "cache below caller root");
        check((fs::status(p).permissions() & shared) == fs::perms::none, "owner-only directory");
    }
#endif
    int serial = 0;
    for (const char* suffix : {".session", ".session.tmp", ".meta", ".meta.tmp"}) {
        const auto stem = "conv-" + std::to_string(++serial);
        const auto foreign = dir / (stem + suffix);
        std::ofstream(foreign) << "untouched";
        check(!store.put(a, id, error) && !store.bytes() && !store.budget().reserved, "collision refused");
        std::string contents;
        std::ifstream(foreign) >> contents;
        check(contents == "untouched", "foreign file preserved");
        fs::remove(foreign);
        for (const auto& file : fs::directory_iterator(dir))
            check(!snapshot_utf8(file.path().filename()).starts_with(stem), "owned files removed");
    }
    uint64_t s = 0;
    Counter b{};
    check(store.put(a, id, error, &s), "retry after collisions");
#ifndef _WIN32
    for (const auto& file : fs::directory_iterator(dir))
        check((file.status().permissions() & shared) == fs::perms::none, "owner-only cache file");
#endif
    const auto one = store.bytes();
    store.close();
    check(store.open(cache, one, error, nullptr, &id) &&
          store.take_serial(s, id, {}, b, error) && b == a, "non-ASCII restart");
    const Counter next{3, 4, {}};
    auto serial_to_try = s;
    for (const auto* suffix : {".session", ".session.tmp", ".meta", ".meta.tmp"}) {
        const auto occupied = store.dir() / ("conv-" + std::to_string(++serial_to_try) + suffix);
        std::ofstream(occupied) << 'x';
        check(!store.put(next, id, error) && !store.evicted() && !store.budget().reserved &&
              store.take_serial(s, id, {}, b, error) && b == a && std::ifstream(occupied).get() == 'x',
              "a pre-existing publication conflict cannot evict the only valid entry");
        fs::remove(occupied);
    }
    check(store.put(next, id, error) && store.evicted() == 1 && !store.find(s), "quota retry");
}

void test(const fs::path& root) {
    publication_failure(root);
#ifndef _WIN32
    interrupted_cleanup(root / "interrupted");
#endif
    quota_failure(root / "quota");
    using Store = SnapshotStore<CounterProvider>;
    const SessionFileIdentity id{3, 99}, other{3, 100};
    const Counter a{1, 2, {3, 4, 5, 6}}, b{7, 8, {}}, c{9, 10, {}};
    Counter output{};
    std::string error;
    Store store;
    check(store.open(root, 4096, error, nullptr, &id), "open");
    uint64_t first = 0;
    check(store.put(a, id, error, &first), "first write");
    const auto used = store.bytes();
    const auto file = store.find(first)->file;
    check(used > fs::file_size(file), "sidecar accounted");
    check(!store.put(b, other, error) && !store.take_serial(first, other, {}, output, error) &&
          store.size() == 1 && output == Counter{}, "identity rejected without touching good entries");
    check(store.best(std::vector<int>{1, 12}, {}, false).tokens == 1, "checkpoint matching");
    check(store.best(std::vector<int>{1, 2, 13}, {}, false).tokens == 2, "full matching");
    check(!store.best(std::vector<int>{1, 2, 13}, {{0, 98}}, false).tokens, "images checked");
    bool caught = false;
    try { store.put(b, id, error, nullptr, {true}); }
    catch (const std::runtime_error&) { caught = true; }
    check(caught && !store.put(b, id, error, nullptr, {false, true}), "reject failed or mis-sized writes");
    check(!store.budget().reserved && store.bytes() == used && store.size() == 1, "write rollback");
    store.close();
    SnapshotStore<OtherProvider> foreign;
    check(foreign.open(root, 4096, error, nullptr, &id) && !foreign.size() && fs::exists(file),
          "independent codec namespace");
    check(foreign.put(b, id, error), "compact representation");
    foreign.close();
    check(foreign.open(root, 4096, error, nullptr, &id) && foreign.size() == 1 &&
          foreign.take(0, id, {}, output, error) && output == b, "compact payload with longer index");
    foreign.close();

    size_t adopted = 0;
    check(store.open(root, 2 * used, error, nullptr, &id, &adopted) && adopted == 1, "restart");
    check(store.take_serial(first, id, {}, output, error) && output == a, "counter state restored");
    check(store.put(b, id, error), "second entry");
    const auto age = store.find(first)->used;
    output = b;
    check(!store.take_serial(first, id, {true}, output, error) && output == b &&
          store.find(first)->used == age, "memory refusal must not refresh LRU");
    check(store.put(c, id, error) && store.size() == 2 && !store.find(first), "LRU after refusal");

    const auto newest = store.best(std::vector<int>{9, 10, 11}, {}, false);
    const auto slot = store.find(newest.serial);
    check(bool(slot), "newest present");
    // Substitute a valid payload of the same size and identity but with
    // different tokens. Only comparing it to its published index catches this.
    size_t written = 0;
    SessionStatus tamper;
    check(fs::remove(slot->file) &&
          CounterProvider::write(snapshot_utf8(slot->file), a, id, written, error, {}, &tamper), "replace payload");
    check(!store.take_serial(newest.serial, id, {}, output, error) && output == b &&
          !store.find(newest.serial), "payload/index mismatch: no state returned");

    // The reader is outside the store mutex. An interleaved write needs
    // space: the borrowed oldest entry must not be selected for eviction.
    store.clear();
    check(store.put(a, id, error, &first) && store.put(b, id, error), "fill quota");
    Store::ReadLease read({1, 84, 9});
    check(store.take_serial(first, id, {false, [&] {
        check(!store.drop_serial(first), "an active read pins its file");
        check(store.put(c, id, error), "publish under pressure");
    }}, output, error, &read) && output == a && store.find(first) &&
          !store.best(std::vector<int>{7, 8, 9}, {}, false).tokens, "evict only an unborrowed entry");
    const auto age_after = store.find(first)->used;
    check(!store.drop_serial(first), "device fence has not completed");
    check(read.commit({1, 84, 9}) && !read.commit({1, 84, 9}), "exactly one device acknowledgement");
    check(store.find(first)->used > age_after, "refresh after device acknowledgement");
    const auto committed = store.find(first)->used;
    for (Store::Request stale : {Store::Request{1, 84, 8}, {0, 84, 9}, {1, 85, 9}}) {
        Store::ReadLease aborted({1, 84, 9});
        check(store.take_serial(first, id, {}, output, error, &aborted) && !aborted.commit(stale) &&
              store.find(first)->used == committed && !store.find(first)->readers, "stale restore rejected");
    }
    caught = false;
    try {
        store.take_serial(first, id, {false, [] { throw std::runtime_error("read interrupted"); }}, output, error);
    } catch (const std::runtime_error&) { caught = true; }
    check(caught && store.drop_serial(first), "throwing read releases the borrowed entry");
    store.clear();
    // A leased file cannot be evicted to make room for a new write under a one-slot cap.
    store.close();
    check(store.open(root, used, error, nullptr, &id) && store.put(a, id, error, &first), "small quota");
    Store::ReadLease pinned({0, 9, 2});
    uint64_t next = 0;
    check(store.take_serial(first, id, {}, output, error, &pinned), "borrow lone entry");
    check(!store.put(b, id, error, &next) && !next && !store.budget().reserved &&
          store.bytes() == used && store.find(first)->readers == 1,
          "refuse write when only pinned entry occupies the cap");
    pinned.cancel();
    check(store.put(b, id, error, &next) && next && store.find(next) && !store.find(first), "retry after unpin");
    check(store.contains_serial(next) && !store.contains_serial(first), "serial lookup follows eviction");
    store.close();
    check(store.open(root, used, error, nullptr, &id) && store.find(next), "retry survives restart");
    const auto before_compare = store.find(next)->used;
    CounterProvider::fail_compare = true;
    caught = false;
    try { store.take_serial(next, id, {}, output, error, &pinned); }
    catch (const std::bad_alloc&) { caught = true; }
    CounterProvider::fail_compare = false;
    check(caught && !store.find(next)->readers && store.find(next)->used == before_compare &&
          store.take_serial(next, id, {}, output, error) && output == b, "throwing validation must unpin without touching");
    store.clear();
    store.close();
    check(store.open(root, 3 * used, error, nullptr, &id), "reset capacity");
    // A stays borrowed and a new B supersedes the old B. Keep the old
    // payload inside a non-empty directory so removing it fails on every
    // platform, even in a privileged build. The bytes remain charged.
    uint64_t older = 0, replacement = 0;
    check(store.put(a, id, error, &first) && store.put(b, id, error, &older) &&
          store.take_serial(first, id, {}, output, error, &pinned), "pin beside replacement");
    const auto blocked = store.find(older)->file;
    const auto saved = root / "saved";
    fs::rename(blocked, saved);
    fs::create_directory(blocked);
    fs::rename(saved, blocked / "payload");
    check(store.put(b, id, error, &replacement) && store.find(replacement) && !store.find(older) &&
          store.find(first)->readers == 1 && !store.budget().reserved &&
          store.bytes() == 2 * used + fs::file_size(blocked / "payload"),
          "failed unlink must not evict the just-published entry");
    fs::rename(blocked / "payload", saved);
    fs::remove(blocked);
    fs::rename(saved, blocked);
    pinned.cancel();
    check(store.take_serial(replacement, id, {}, output, error) && output == b &&
          store.put(c, id, error) && store.find(replacement) && store.bytes() == 3 * used &&
          !fs::exists(blocked), "retry cleanup before the next reservation");
    store.clear();
    check(!store.put(a, id, error, nullptr, {false, false, [&] { store.clear(); }}) &&
          !store.size() && !store.budget().reserved, "clear prevents late publication");
    store.clear();
    check(store.put(a, id, error, &first), "publish after cancellation");
    const auto source = store.find(first)->file;
    Store::ReadLease abandoned({0, 7, 2});
    check(store.take_serial(first, id, {}, output, error, &abandoned), "borrow before clear");
    store.clear();
    check(fs::exists(source) && !abandoned.current({0, 7, 2}) && !store.best(std::vector<int>{1,2,3}, {}, false).tokens,
          "clear hides, but cannot unlink a borrowed payload");
    check(!abandoned.commit({0, 7, 2}) && !fs::exists(source) && !store.bytes(), "clear drains the last reader");
    // The production background writer owns the bytes while the main
    // thread invalidates the generation. Do not rely on sleep or disk speed.
    std::promise<void> payload_ready, resume;
    auto fence = resume.get_future();
    BackgroundWriter<Counter> writer([&](const Counter& value) -> uint64_t {
        uint64_t serial = 0;
        std::string reason;
        store.put(value, id, reason, &serial, {false, false, [&] {
            payload_ready.set_value();
            if (fence.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
                throw std::runtime_error("writer barrier timed out");
        }});
        return serial;
    });
    writer.push(Counter(a));
    check(payload_ready.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready, "writer started");
    writer.push(Counter(b));
    const auto returned = writer.take_queued();
    store.clear();
    resume.set_value();
    writer.wait_idle();
    auto completed = writer.take_done();
    check(returned.size() == 1 && returned[0] == b && completed.size() == 1 &&
          !completed[0].serial && completed[0].item == a && !store.size() && !store.budget().reserved,
          "queued and writing captures drain without late publication");
    check(store.put(a, id, error, &first), "fresh writer generation");
    for (uint64_t seq = 1; seq <= 100; ++seq) {
        Store::Request token{int(seq % 8), seq, seq / 8};
        Store::ReadLease r(token);
        const auto before = store.find(first)->used;
        check(store.take_serial(first, id, {}, output, error, &r), "read before reuse");
        if (seq % 2) r.cancel();
        ++token.generation;
        check(!r.commit(token) && store.find(first)->used == before &&
              !store.find(first)->readers, "late callback cannot promote a reused slot");
    }
}
} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("snapshot-provider-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(root)) return 2;
    int rc = 0;
    try { test(root); }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); rc = 1; }
    fs::remove_all(root);
    return rc;
}
