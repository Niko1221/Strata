// Concurrent split-stage appends in both STRATA_QSA_DUMP wire formats. No GPU.
#include "../../src/prefill/qsa_dump.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

namespace fs = std::filesystem;
using strata::prefill::append_qsa_dump;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return false; } } while (0)

static constexpr int chunks = 12, cap = 2051;

static bool exercise(const fs::path& path, bool with_steps) {
    const auto name = path.string();
    std::atomic<int> ready{0};
    std::string errors[2];
    auto writer = [&](int stage) {
        const int layer = stage ? 9 : 4;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int start = 256 * chunk, count = chunk == chunks - 1 ? 255 : 256;
            const int32_t header[4] = {layer, start, count, cap};
            std::vector<int32_t> ids(count * cap, -layer), steps;
            for (int row = 0; row < count; ++row) {
                const int pos = start + row, width = std::min(cap, pos + 1);
                for (int i = 0; i < width; ++i) ids[row * cap + i] = pos + 1 - width + i;
                if (with_steps) steps.insert(steps.end(), {pos, pos + 1, (pos + 1) / 4, width});
            }
            if (!chunk) {
                ++ready;
                while (ready < 2) std::this_thread::yield();
            }
            if (!append_qsa_dump(name.c_str(), header, ids, steps, errors[stage])) return;
        }
    };
    std::thread other(writer, 1);
    writer(0);
    other.join();
    CHECK(errors[0].empty() && errors[1].empty());

    std::ifstream file(path, std::ios::binary);
    int next[2] = {};
    for (int n = 0; n < 2 * chunks; ++n) {
        int32_t h[4];
        CHECK(file.read(reinterpret_cast<char*>(h), sizeof(h)));
        CHECK(h[0] == 4 || h[0] == 9);
        const int chunk = next[h[0] == 9]++;
        CHECK(chunk < chunks && h[1] == 256 * chunk && h[2] == (chunk == chunks - 1 ? 255 : 256) && h[3] == cap);
        for (int row = 0; row < h[2]; ++row) {
            int32_t ids[cap];
            CHECK(file.read(reinterpret_cast<char*>(ids), sizeof(ids)));
            const int nkv = h[1] + row + 1, width = std::min(nkv, cap);
            for (int i = 0; i < cap; ++i) CHECK(ids[i] == (i < width ? nkv - width + i : -h[0]));
        }
        if (with_steps) for (int row = 0; row < h[2]; ++row) {
            int32_t step[4];
            CHECK(file.read(reinterpret_cast<char*>(step), sizeof(step)));
            const int pos = h[1] + row;
            CHECK(step[0] == pos && step[1] == pos + 1 && step[2] == (pos + 1) / 4);
            CHECK(step[3] == std::min(pos + 1, cap));
        }
    }
    CHECK(next[0] == chunks && next[1] == chunks);
    CHECK(file.peek() == EOF && file.eof() && !file.bad());
    std::printf("steps=%d: %d records, exact ids, EOF\n", int(with_steps), 2 * chunks);
    return true;
}

int main() {
    const fs::path dir = "qsa_dump_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (!fs::create_directory(dir)) return 1;
    std::string err;
    const int32_t header[4] = {0, 0, 1, 1};
    const bool ok = !append_qsa_dump(dir.string().c_str(), header, {0}, {}, err) && !err.empty() &&
                    exercise(dir / "ids.bin", false) && exercise(dir / "steps.bin", true);
    fs::remove(dir / "ids.bin");
    fs::remove(dir / "steps.bin");
    fs::remove(dir);
    return ok ? 0 : 1;
}
