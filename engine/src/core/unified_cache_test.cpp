#include "strata/core/unified_session_cache.hpp"
#include <stdexcept>

namespace fs = std::filesystem;
using Store = strata::core::UnifiedCache<int>;
#define CHECK(cond) do { if (!(cond)) throw std::runtime_error(#cond); } while (false)

static bool put(Store& store, int id, int value) {
    return store.put(id, sizeof(int), 32, [value](int& meta, uint8_t* bytes) {
        meta = value;
        std::fill_n(bytes, 32, value);
        return true;
    });
}

// Exercise session policy without inference code, weights or a GPU.
static void session_policy() {
    using Sessions = strata::core::UnifiedSessionCache<int, int>;
    using View = Sessions::View;
    Sessions::Tokens ids;
    int score = 0, captures = 0, restored = 0;
    bool valid = true;
    size_t bytes = 32;
    Sessions::Callbacks cb;
    cb.live = [&] { return View{valid ? &ids : nullptr, score}; };
    cb.match = [&](View view, int live_score) {
        return view.ids == &ids ? live_score : view.state;
    };
    cb.measure = [&](View) { return bytes; };
    cb.capture = [&](View view, uint8_t* dst) {
        ++captures;
        dst[0] = uint8_t(view.ids->front());
        return true;
    };
    cb.restore = [&](View view, const uint8_t* src) {
        CHECK(src[0] == view.ids->front());
        restored = src[0];
    };
    bool rejected = false;
    try { Sessions incomplete(4096, 2, {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);

    Sessions sessions(4096, 2, cb);
    ids = {9};
    CHECK(!sessions.park());
    ids = {1, 2, 3, 4};
    score = 4;
    CHECK(sessions.park());
    CHECK(!sessions.park());
    ids = {5, 6, 7, 8, 9};
    score = 2;
    CHECK(sessions.park());
    CHECK(captures == 2);
    ids = {8, 7, 6, 5};
    score = 0;
    CHECK(!sessions.resume(3)); // gain below threshold
    CHECK(captures == 2);
    CHECK(sessions.resume(2)); // best match beats most recent
    CHECK(restored == 1 && captures == 3);
    valid = false;
    CHECK(!sessions.park());
    CHECK(sessions.resume(0));
    CHECK(restored == 5);
    CHECK(sessions.resume(0)); // partial branch retained
    CHECK(restored == 5 && captures == 3);

    Sessions tight(1024, 2, cb);
    valid = true;
    bytes = 768;
    ids = {7, 7};
    score = 2;
    CHECK(tight.park());
    ids = {8, 8};
    CHECK(tight.resume(0));
    CHECK(restored == 7 && captures == 4); // incoming handle blocked outgoing allocation
    CHECK(tight.park()); // restore released the incoming handle

    cb.minimum_gain = 1;
    cb.slots = 1;
    Sessions single(4096, 2, cb);
    CHECK(single.park());
    ids = {9, 9};
    auto hit = single.select(1);
    CHECK(hit && hit.matched() == 2);
    CHECK(single.commit(std::move(hit), true));
    CHECK(restored == 8 && single.size() == 1);
    CHECK(single.contains({&ids, score}));

    cb.slots = 3;
    cb.supersedes = [](View fresh, View old) {
        return fresh.ids->front() == old.ids->front();
    };
    Sessions turns(4096, 2, cb);
    CHECK(turns.park());
    ids = {8, 9};
    CHECK(turns.park());
    ids = {9, 1, 2};
    CHECK(turns.park());
    CHECK(turns.size() == 2 && turns.contains({&ids, score}));
}

// Exercise the same registration as a backend, with no explicit publication,
// writer synchronization or index refresh.
static void managed_sessions(const fs::path& root) {
    using namespace strata::core;
    using Sessions = UnifiedSessionCache<int, int>;
    SessionCacheOptions options;
    CHECK(options.parse_cache_option("--conversation-cache-mib", "1"));
    options.conversation_cache_min_free_mib = 0;
    Sessions::Tokens ids(1024, 1);
    constexpr size_t bytes = 600 * 1024;
    Sessions::Callbacks cb;
    cb.live = [&] { return Sessions::View{&ids, ids.front()}; };
    cb.measure = [](auto) { return bytes; };
    cb.match = [](auto v, int request) { return v.state == request ? v.ids->size() : 0; };
    cb.capture = [](auto v, uint8_t* dst) {
        std::fill_n(dst, bytes, v.state);
        return true;
    };
    cb.restore = [&](auto v, const uint8_t* src) {
        CHECK(src[0] == v.state && src[bytes - 1] == v.state);
        ids = *v.ids;
    };
    for (bool disk : {false, true}) {
        if (disk) {
            options.conversation_cache_dir = root.string();
            options.conversation_cache_disk_mib = 4;
        }
        Sessions sessions(options, {1, 2}, cb, [](int x) { return SessionLayout{uint64_t(x)}; },
            [] {
                HostRamBudget budget;
                budget.usable_budget_bytes = 1 << 20;
                return budget;
            });
        ids.assign(1024, 1);
        CHECK(sessions.park());
        ids.assign(1024, 2);
        CHECK(sessions.park());
        CHECK(sessions.resume(1) == disk);
        CHECK(ids.front() == (disk ? 1 : 2));
    }
}

int main() {
    session_policy();
    Store::Handle held;
    {
        Store store(72);
        CHECK(put(store, 1, 1) && put(store, 2, 2));
        held = store.get(1);
        CHECK(put(store, 3, 3) && !store.get(2));
        CHECK(!store.put(1, 4, 32, [](int&, uint8_t*) { return false; }));
        CHECK(store.get(1).data[0] == 1);
        CHECK(put(store, 3, 3)); // failed capture can evict another key during reservation
        store.erase(1);
        CHECK(!store.get(1) && store.resident() == 72);
        CHECK(!store.put(4, 4, 70, [](int&, uint8_t*) { return true; }));
        CHECK(put(store, 4, 4) && !store.get(3));
    }
    CHECK(*held.index == 1 && held.data[31] == 1);
    Store blocked(128, [](size_t){ return false; });
    CHECK(!put(blocked, 1, 1));
    // The writer shares the RAM allocation. SnapshotStore alone decides
    // what fits, including its 1 MiB transient reservation.
    using namespace strata::core;
    auto root = fs::temp_directory_path() / ("unified-test-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(root));
    managed_sessions(root);
    for (size_t capacity : {0, 1, 2}) {
        SessionSnapshots snapshots({1, 2});
        Store store(44);
        std::string error;
        CHECK(snapshots.open(root, (1u << 20) + 32 + capacity * (72 + 4 + 32), error));
        store.on_capture([&](const Store::Handle& h) {
            return snapshots.publish<Store::Backing>({{*h.index}, {1, 2, 3}, h.data, h.size});
        });
        auto save = [&](int id) {
            CHECK(put(store, id, id));
            snapshots.drain();
            store.refresh();
        };
        save(1);
        save(2);
        if (!capacity) {
            CHECK(store.size() == 1 && !store.get(1) && store.get(2).data[0] == 2);
            continue;
        }
        CHECK(store.size() == 2 && store.resident() == 40);
        if (capacity == 1) {
            save(3);
            CHECK(store.size() == 2 && !store.get(1)); // SSD LRU removed the old index
            CHECK(store.get(2).data[31] == 2);
            CHECK(store.get(3).data[31] == 3);
            continue;
        }
        CHECK(store.get(1).data[31] == 1);
        save(3);
        bool corrupted = false;
        for (const auto& path : fs::recursive_directory_iterator(root)) {
            if (path.path().filename() == "conv-2.session") {
                std::fstream file(path.path(), std::ios::binary | std::ios::in | std::ios::out);
                file.seekp(-1, std::ios::end);
                corrupted = bool(file.put('X'));
            }
        }
        CHECK(corrupted && !store.get(2));
        CHECK(store.get(3).data[31] == 3);
        store.clear();
        CHECK(!store.size() && !store.resident());
        CHECK(put(store, 4, 4)); // teardown drains an outstanding write
    }
    CHECK(fs::is_empty(root / "format-21"));
    fs::remove(root / "format-21");
    fs::remove(root);
}
