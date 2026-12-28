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
    static uint64_t encoded_bytes(const Counter& c, const WriteOptions&) { return encoded_bytes(c); }
    static uint64_t encoded_bytes(const Counter&) { return sizeof(Counter) + 2 * sizeof(uint64_t); }
    static bool write(const std::string& path, const Counter& c, SessionFileIdentity id, size_t& n,
                      std::string&, WriteOptions opt, SessionStatus* = nullptr) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&id.model), sizeof id.model);
        out.write(reinterpret_cast<const char*>(&id.config), sizeof id.config);
        if (opt.throws) throw std::runtime_error("interrupted");
        out.write(reinterpret_cast<const char*>(&c), sizeof c);
        out.close();
        if (opt.during) opt.during();
        n = encoded_bytes(c) + opt.miscount;
        return !out.fail();
    }
    static bool read(const std::string& path, SessionFileIdentity id, Counter& c, size_t& n,
                     std::string&, ReadLimits limits, SessionStatus* status) {
        if (limits.during) limits.during();
        if (limits.refuse) {
            status->error = SessionError::memory;
            return false;
        }
        std::ifstream in(path, std::ios::binary);
        SessionFileIdentity got{};
        in.read(reinterpret_cast<char*>(&got.model), sizeof got.model);
        in.read(reinterpret_cast<char*>(&got.config), sizeof got.config);
        in.read(reinterpret_cast<char*>(&c), sizeof c);
        n = encoded_bytes(c);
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

void test(const fs::path& root) {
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
    check(CounterProvider::write(slot->file.string(), a, id, written, error, {}), "replace payload");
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
