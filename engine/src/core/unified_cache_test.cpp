#include "strata/core/unified_session_cache.hpp"
#include <stdexcept>
#ifdef __linux__
#include <sys/wait.h>
#endif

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
    cb.key = [](auto) { return Sessions::Key{}; };
    auto live = [&] { return View{valid ? &ids : nullptr, score}; };
    cb.match = [&](View view, int live_score) {
        return view.ids == &ids ? live_score : view.state;
    };
    cb.size = [&](View) { return Sessions::Size{bytes}; };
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
    CHECK(!sessions.put(live()));
    ids = {1, 2, 3, 4};
    score = 4;
    CHECK(sessions.put(live()));
    CHECK(!sessions.put(live()));
    ids = {5, 6, 7, 8, 9};
    score = 2;
    CHECK(sessions.put(live()));
    CHECK(captures == 2);
    ids = {8, 7, 6, 5};
    score = 0;
    CHECK(!sessions.get(3, live())); // gain below threshold
    CHECK(captures == 2);
    CHECK(sessions.get(2, live())); // best match beats most recent
    CHECK(restored == 1 && captures == 3);
    valid = false;
    CHECK(!sessions.put(live()));
    CHECK(sessions.get(0, live()));
    CHECK(restored == 5);
    CHECK(sessions.get(0, live())); // partial branch retained
    CHECK(restored == 5 && captures == 3);

    Sessions tight(1024, 2, cb);
    valid = true;
    bytes = 768;
    ids = {7, 7};
    score = 2;
    CHECK(tight.put(live()));
    ids = {8, 8};
    CHECK(tight.get(0, live()));
    CHECK(restored == 7 && captures == 4); // incoming handle blocked outgoing allocation
    CHECK(tight.put(live())); // restore released the incoming handle

    cb.minimum_gain = 1;
    cb.slots = 1;
    Sessions single(4096, 2, cb);
    CHECK(single.put(live()));
    ids = {9, 9};
    auto hit = single.select(1, live());
    CHECK(hit && hit.matched() == 2);
    CHECK(single.commit(std::move(hit), live(), true));
    CHECK(restored == 8 && single.size() == 1);
    CHECK(single.contains({&ids, score}));

    cb.slots = 3;
    cb.supersedes = [](View fresh, View old) {
        return fresh.ids->front() == old.ids->front();
    };
    Sessions turns(4096, 2, cb);
    CHECK(turns.put(live()));
    ids = {8, 9};
    CHECK(turns.put(live()));
    ids = {9, 1, 2};
    CHECK(turns.put(live()));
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
    cb.key = [](auto) { return Sessions::Key{}; };
    auto live = [&] { return Sessions::View{&ids, ids.front()}; };
    cb.size = [](auto v) { return Sessions::Size{bytes, 0, {uint64_t(v.state)}}; };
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
        Sessions sessions(options, {1, 2}, cb, 1024,
            [] {
                HostRamBudget budget;
                budget.usable_budget_bytes = 1 << 20;
                return budget;
            });
        ids.assign(1024, 1);
        CHECK(sessions.put(live()));
        ids.assign(1024, 2);
        CHECK(sessions.put(live()));
        CHECK(sessions.get(1, live()) == disk);
        CHECK(ids.front() == (disk ? 1 : 2));
    }
}


static void direct_sessions(const fs::path& root) {
    using namespace strata::core;
    using Sessions = UnifiedSessionCache<int, int>;
    static size_t free_bytes;
    auto probe = [] { HostRamBudget b; b.usable_budget_bytes = free_bytes; return b; };
    SessionCacheOptions options{1, root.string(), 6, 0};
    Sessions::Tokens ids(1025, 1);
    size_t bytes = 0;
    int captures = 0, mapped_saves = 0, mapped_restores = 0;
    Sessions::Callbacks cb;
    cb.key = [](auto) { return Sessions::Key{}; };
    auto live = [&] { return Sessions::View{&ids, ids.front()}; };
    cb.match = [](auto v, int request) { return v.state == request ? v.ids->size() : 0; };
    cb.size = [&](auto v) { return Sessions::Size{bytes, 0, {uint64_t(v.state)}}; };
    cb.capture = [&](auto v, uint8_t* dst) {
        ++captures;
        // A backend may hand back finished parts of a mapping while it writes the rest.
        const size_t half = bytes / 2;
        std::fill_n(dst, half, v.state);
        if (v.mapped) { ++mapped_saves; settle_mapping(dst, half, true); }
        std::fill_n(dst + half, bytes - half, v.state);
        if (v.mapped) settle_mapping(dst + half, bytes - half, true);
        return v.state != 3;
    };
    cb.restore = [&](auto v, const uint8_t* src) {
        if (v.mapped) { ++mapped_restores; settle_mapping(src, bytes / 2, false); }
        CHECK(std::all_of(src, src + bytes, [&](auto x) { return x == v.state; }));
        ids = *v.ids;
    };
    // RFC #11744: switch away from a 217K-token chat and restore it from
    // SSD. Scale the payload down to 5 MiB against a 4 MiB RAM limit, then
    // cross the 64 MiB part that checksum() releases at a time, with a tail.
    for (size_t payload : {size_t(5) << 20, (size_t(65) << 20) + 17}) {
        SessionCacheOptions small_ram{4, (root / "long-chat").string(), 192, 0};
        free_bytes = 32 << 20;
        bytes = payload;
        mapped_saves = mapped_restores = 0;
        Sessions sessions(small_ram, {1, 2}, cb, 1024, probe);
        ids.assign(217000, 1);
        CHECK(sessions.put(live()) && sessions.resident() < bytes);
        ids.assign(1025, 2);
        CHECK(sessions.get(1, live()));
        CHECK(ids == Sessions::Tokens(217000, 1));
        CHECK(sessions.get(2, live()));
        CHECK(ids == Sessions::Tokens(1025, 2));
        CHECK(mapped_saves >= 2 && mapped_restores == 2);
        sessions.clear();
    }
    for (bytes = 512 << 10; bytes <= (2 << 20); bytes *= 4) {
        free_bytes = bytes < (1 << 20) ? 16384 : 4 << 20;
        Sessions sessions(options, {1, 2}, cb, 1024, probe);
        ids.assign(1025, 1);
        CHECK(sessions.put(live()) && sessions.resident() < 16384);
        ids.assign(1025, 2);
        CHECK(sessions.put(live()) && sessions.size() == 2);
        { auto cancelled = sessions.select(1, live()); CHECK(cancelled); }
        CHECK(sessions.get(1, live()) && ids.front() == 1);
        CHECK(sessions.get(2, live()) && ids.front() == 2);
        sessions.clear();
        CHECK(sessions.put(live()));
        bool corrupted = false;
        for (const auto& path : fs::recursive_directory_iterator(root)) {
            if (path.path().extension() != ".session") continue;
            std::fstream file(path.path(), std::ios::binary | std::ios::in | std::ios::out);
            file.seekp(-1, std::ios::end);
            corrupted = bool(file.put('X'));
        }
        ids.assign(1025, 3);
        CHECK(corrupted && !sessions.select(2, live()));
        sessions.clear();
        captures = 0;
        CHECK(!sessions.put(live()) && captures == 1 && !sessions.size() && !sessions.resident());
        free_bytes = 0;
        CHECK(!sessions.put(live()) && captures == 1);
    }
    free_bytes = 16384;
    // The Qwen-style temporary tier also handles entries larger than RAM.
    {
        auto temporary = options;
        temporary.conversation_cache_disk_mib = 0;
        CHECK(temporary.parse_cache_option("--conversation-spill-mib", "64"));
        temporary.session_min_free_mib = 0;
        bytes = 2 << 20;
        Sessions sessions(temporary, {1, 2}, cb, 1024, probe);
        ids.assign(1025, 1);
        CHECK(!sessions.persistent() && sessions.put(live()) && sessions.resident() < 16384);
        ids.assign(1025, 2);
        CHECK(sessions.get(1, live()) && ids.front() == 1);
        CHECK(sessions.get(2, live()) && ids.front() == 2);
    }
    // One-slot swap retires the selected entry before restore. Its mapped
    // bytes must survive until the callback returns, then release the lease.
    cb.slots = 1;
    bytes = 512 << 10;
    {
        Sessions single(options, {1, 2}, cb, 1024, probe);
        ids.assign(1025, 1);
        CHECK(single.put(live()));
        ids.assign(1025, 2);
        for (int i = 0; i < 12; ++i) {
            const int next = 1 + i % 2;
            CHECK(single.commit(single.select(next, live()), live(), true));
            CHECK(single.size() == 1 && ids.front() == next);
        }
        // RAM can become available again after the direct write.
        free_bytes = 2 << 20;
        CHECK(single.get(1, live()) && ids.front() == 1);
    }
    free_bytes = 16384;
    options.conversation_cache_disk_mib = 1;
    Sessions small(options, {1, 2}, cb, 1024, probe);
    captures = 0;
    CHECK(!small.put(live()) && !captures && !small.size());
}

static void persistent_sessions(const fs::path& root) {
    using namespace strata::core;
    using Sessions = UnifiedSessionCache<int, int>;
    SessionCacheOptions options;
    CHECK(!options.conversation_spill_persist && options.conversation_spill_idle_s == 20);
    CHECK(options.parse_cache_option("--conversation-cache-mib", "1"));
    CHECK(options.parse_cache_option("--conversation-cache-min-free-mib", "0"));
    CHECK(options.parse_cache_option("--conversation-spill-dir", root.string().c_str()));
    CHECK(options.parse_cache_option("--conversation-spill-mib", "64"));
    CHECK(options.parse_cache_option("--session-min-free-mib", "0"));
    CHECK(options.parse_cache_option("--conversation-spill-idle-s", "0"));
    CHECK(options.conversation_spill_idle_s == 0);
    for (auto bad : {"-1", "2x", "2147483648"}) {
        bool refused = false;
        try { options.parse_cache_option("--conversation-spill-idle-s", bad); }
        catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused);
    }
    options.conversation_spill_persist = true;
    Sessions::Tokens ids;
    Sessions::Callbacks cb;
    cb.key = [](auto v) { return Sessions::Key{{uint64_t(v.state)}, uint64_t(v.state)}; };
    auto live = [&] { return Sessions::View{ids.empty() ? nullptr : &ids, ids.empty() ? 0 : ids.front()}; };
    cb.match = [](auto v, int request) { return v.state == request ? v.ids->size() : 0; };
    cb.size = [](auto v) { return Sessions::Size{size_t(v.state) << 19, 0, {uint64_t(v.state)}}; };
    cb.capture = [&](auto v, uint8_t* dst) {
        std::fill_n(dst, cb.size(v).payload, v.state);
        return true;
    };
    cb.restore = [&](auto v, const uint8_t* src) {
        CHECK(std::all_of(src, src + cb.size(v).payload, [&](auto x) { return x == v.state; }));
        ids = *v.ids;
    };
    cb.archive = [](SessionArchive& ar, const auto& tokens, int& state) {
        return ar.number(state) && state == tokens.front() && state >= 1 && state <= 4;
    };

    int recoveries = 0;
    cb.recovery = [&](SessionArchive& ar, const auto& tokens, int& state) {
        if (ar.reading()) ++recoveries;
        return ar.number(state) && state == tokens.front();
    };
    auto probe = [] { HostRamBudget b; b.usable_budget_bytes = 4 << 20; return b; };
    SessionFileIdentity identity{11, session_version_key(22, "0.1.96"), 1};
    auto save = [&] {
        Sessions writer(options, identity, cb, 1024, probe);
        CHECK(writer.persistent());
        Sessions second(options, identity, cb, 1024, probe);
        CHECK(!second.persistent() && !second.size());
        ids.assign(1024, 1);
        CHECK(writer.put(live()));
        ids.assign(1024, 4);
        CHECK(writer.put(live()));
        ids.assign(1024, 2);
        writer.stop(live()); // final live state and any remaining RAM entries
    };
#ifdef __linux__
    auto child = fork();
    CHECK(child >= 0);
    if (!child) { save(); _exit(0); }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
    save();
#endif
    ids.clear();
    {
        Sessions other(options, {11, session_version_key(22, "0.1.97"), 1}, cb, 1024, probe);
        CHECK(!other.size());
    }
    {
        Sessions reader(options, identity, cb, 1024, probe);
        CHECK(reader.persistent() && reader.get(1, live()) && ids.front() == 1);
        CHECK(reader.get(4, live()) && ids.front() == 4);
        CHECK(reader.get(2, live()) && ids.front() == 2);
    }
    ids.clear();
    {
        auto idle_options = options;
        idle_options.conversation_spill_idle_s = 20;
        idle_options.conversation_cache_mib = 4;
        Sessions idle(idle_options, identity, cb, 1024, probe);
        ids.assign(1024, 3);
        CHECK(idle.idle(live()));
        CHECK(!idle.idle(live())); // unchanged state is not written twice
    }
    ids.clear();
    {
        Sessions reader(options, identity, cb, 1024, probe);
        CHECK(reader.get(3, live()) && ids.front() == 3);
    }
    ids.clear();
    {
        auto off = options;
        off.conversation_spill_mib = 0;
        Sessions disabled(off, identity, cb, 1024, probe);
        CHECK(!disabled.persistent() && !disabled.size() && !disabled.idle(live()));
        off.conversation_spill_mib = 63;
        Sessions small(off, identity, cb, 1024, probe);
        CHECK(!small.persistent() && !small.size());
    }
    ids.clear();
    for (const auto& f : fs::recursive_directory_iterator(root)) {
        if (f.path().extension() != ".session") continue;
        std::fstream file(f.path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(24);
        file.write("bad hash", 8);
    }
    CHECK(recoveries == 0);
    {
        Sessions recovered(options, identity, cb, 1024, probe);
        CHECK(recoveries > 0 && recovered.get(3, live()) && ids.front() == 3);
    }
    ids.clear();
    auto flip = [&](int offset) {
        for (const auto& f : fs::recursive_directory_iterator(root)) {
            if (f.path().extension() != ".session") continue;
            std::fstream file(f.path(), std::ios::binary | std::ios::in | std::ios::out);
            file.seekg(offset, offset < 0 ? std::ios::end : std::ios::beg);
            auto pos = file.tellg();
            int byte = file.get();
            CHECK(byte != EOF);
            file.seekp(pos);
            CHECK(file.put(char(byte ^ 1)));
        }
    };
    flip(-1);
    {
        Sessions damaged(options, identity, cb, 1024, probe);
        CHECK(damaged.size() && !damaged.get(3, live()));
    }
    flip(-1);
    flip(32); // primary decoder rejects the state before checking the hash
    {
        Sessions recovered(options, identity, cb, 1024, probe);
        CHECK(recovered.size() && recovered.get(1, live()));
    }
    ids.clear();
    flip(36); // damage the independent recovery record too
    Sessions broken(options, identity, cb, 1024, probe);
    CHECK(!broken.size() && !broken.select(1, live()));
    broken.clear();
}

static void registered_types(const fs::path& root) {
    using namespace strata::core;
    using Sessions = UnifiedSessionCache<int, std::vector<int32_t>>;
    SessionCacheOptions options{1, root.string(), 64, 0};
    options.conversation_spill_persist = true;
    options.session_min_free_mib = 0;
    auto probe = [] { HostRamBudget b; b.usable_budget_bytes = 4 << 20; return b; };
    Sessions::Tokens ids(1024, 5);
    Sessions::Callbacks prefix;
    prefix.key = [](auto v) { return Sessions::Key{{uint64_t(v.state)}, uint64_t(v.state)}; };
    prefix.match = [](auto v, const auto& req) {
        auto end = std::mismatch(v.ids->begin(), v.ids->end(), req.begin(), req.end()).first;
        return size_t(end - v.ids->begin());
    };
    prefix.size = [](auto) { return Sessions::Size{600 << 10, 0, {1}}; };
    prefix.capture = [](auto, auto dst) { std::fill_n(dst, 600 << 10, 1); return true; };
    prefix.restore = [](auto v, auto src) { CHECK(v.matched == 1024 && src[0] == 1); };
    prefix.archive = [](SessionArchive& ar, const auto&, int& state) { return ar.number(state); };
    auto exact = prefix;
    exact.slots = 1;
    exact.match = [](auto v, const auto& req) { return *v.ids == req ? req.size() : 0; };
    exact.capture = [](auto, auto dst) { std::fill_n(dst, 600 << 10, 2); return true; };
    exact.restore = [](auto v, auto src) { CHECK(v.matched == 1024 && src[0] == 2); };
    SessionFileIdentity identity{33, 44, 1};
    {
        Sessions cache(options, identity, prefix, 1024, probe);
        cache.register_type("object", exact);
        for (auto name : {"", "object", "session"}) {
            bool rejected = false;
            try { cache.register_type(name, exact); }
            catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected);
        }
        CHECK(cache.put({&ids, 7}));
        CHECK(cache.put("object", {&ids, 7}));
        CHECK(!cache.put("object", {&ids, 7}));
        CHECK(cache.size() == 2 && cache.resident() <= (1 << 20));
        cache.stop({});
    }
    {
        Sessions cache(options, identity, prefix, 1024, probe);
        CHECK(cache.size() == 1);
        cache.register_type("object", exact);
        CHECK(cache.size() == 2);
        auto longer = ids;
        longer.push_back(6);
        CHECK(!cache.get("object", longer));
        CHECK(cache.get("object", ids));
        CHECK(cache.get(longer, {}));
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && (argc != 2 || std::string(argv[1]) != "--direct-sessions")) return 2;
    auto root = fs::temp_directory_path() / ("unified-test-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(root));
    if (argc == 2) {
        direct_sessions(root);
        fs::remove_all(root);
        return 0;
    }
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
    managed_sessions(root);
    direct_sessions(root);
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
    CHECK(fs::is_empty(root / ("format-" + std::to_string(SessionImageProvider::format_id))));
    fs::remove(root / ("format-" + std::to_string(SessionImageProvider::format_id)));
    {
        auto a = root / "a", b = root / "b";
        std::ofstream(a) << "test weights";
        const auto key = session_file_key(a.string(), 123);
        fs::rename(a, b);
        CHECK(key && session_file_key(b.string(), 123) == key);
        std::ofstream(b) << "new  weights";
        CHECK(session_file_key(b.string(), 123) != key);
        SessionCacheOptions opts;
        opts.resolve_spill_dir((root / "packs" / "model").string());
        CHECK(fs::path(opts.conversation_cache_dir) == root / "conversation-spill");
    }
    persistent_sessions(root / "persist");
    registered_types(root / "types");
    fs::remove_all(root);
}
