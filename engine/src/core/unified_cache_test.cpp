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
    using Sessions = strata::core::UnifiedSessionCache<int>;
    using Tokens = std::vector<int32_t>;
    Sessions sessions(4096, 2);
    int captures = 0, parks = 0, restored = 0;
    const auto save = [&](const Tokens& ids, int score) {
        return sessions.park(ids, score, [] { return 32; }, [&](uint8_t* data) {
            ++captures;
            data[0] = uint8_t(ids.front());
            return true;
        });
    };
    const auto match = [](const Tokens&, int score) { return score; };
    const auto park = [&] { ++parks; };
    const auto restore = [&](const Tokens& ids, int, const uint8_t* data) {
        CHECK(data[0] == ids.front());
        restored = ids.front();
    };
    CHECK(!save({9}, 1));
    CHECK(save({1, 2, 3, 4}, 4));
    CHECK(!save({1, 2, 3, 4}, 4));
    CHECK(save({5, 6, 7, 8, 9}, 2));
    CHECK(captures == 2);
    CHECK(!sessions.resume(4, 3, match, park, restore)); // gain below threshold
    CHECK(parks == 0);
    CHECK(sessions.resume(4, 2, match, park, restore));  // best match beats most recent
    CHECK(restored == 1 && parks == 1);
    CHECK(sessions.resume(4, 0, match, park, restore));
    CHECK(restored == 5);
    CHECK(sessions.resume(4, 0, match, park, restore)); // partial branch retained
    CHECK(restored == 5);

    Sessions tight(1024, 2);
    const auto fill = [&](int id) {
        return tight.park({id, id}, 2, [] { return 768; }, [](uint8_t* dst) {
            dst[0] = 7;
            return true;
        });
    };
    CHECK(fill(7));
    CHECK(tight.resume(2, 0, match, [&] { CHECK(!fill(8)); }, restore));
    CHECK(restored == 7);
    CHECK(fill(8)); // restore released the incoming handle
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
    auto root = fs::temp_directory_path() / ("unified-test-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(root));
    {
        Store store(44);
        std::string error;
        CHECK(store.enable_disk(root, 64, error));
        CHECK(put(store, 1, 7) && put(store, 2, 8));
        CHECK(store.size() == 2 && store.resident() == 40 && store.disk_bytes() == 64);
        CHECK(store.get(1).data[31] == 7);
        CHECK(put(store, 3, 9));
        store.flush();
        CHECK(store.disk_bytes() == 64 && !store.get(2));
        for (auto& path : fs::recursive_directory_iterator(root)) {
            if (path.path().filename() == "1.blob")
                std::ofstream(path.path(), std::ios::binary) << std::string(32, 'X');
        }
        CHECK(!store.get(1) && store.size() == 1);
        CHECK(store.get(3).data[31] == 9);
        CHECK(put(store, 4, 10));
        store.erase(4);
        CHECK(!store.get(4) && store.disk_bytes() == 32);
        CHECK(put(store, 3, 11));
        CHECK(store.get(3).data[0] == 11);
    }
    CHECK(fs::is_empty(root));
    fs::remove(root);
}
