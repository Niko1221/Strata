#include "strata/core/unified_cache.hpp"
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

int main() {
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
