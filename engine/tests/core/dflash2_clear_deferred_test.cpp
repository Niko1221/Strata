// Regression test for Dflash2Drafter::copy_state_from() and reset() clearing deferred tap ranges.
// Uses a minimal synthetic DF2P v1 pack; skips with exit code 77 when no CUDA/HIP device is present.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

namespace {

bool write_min_df2p(const std::string& path) {
    const std::string index =
        "cfg hidden 2560\n"
        "cfg layers 1\n"
        "cfg heads 32\n"
        "cfg kv_heads 8\n"
        "cfg head_dim 128\n"
        "cfg inter 7680\n"
        "cfg window 2048\n"
        "cfg rope_theta 10000\n"
        "cfg eps 1e-6\n"
        "cfg conv_group 16\n"
        "cfg rank 256\n"
        "cfg mask_token 0\n"
        "cfg vocab 1\n"
        "cfg taps 1\n"
        "t dummy f32 1 1 0 4\n";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {0x50324644u, 1u, static_cast<uint32_t>(index.size())};  // "DF2P" LE
    const uint32_t dummy = 0u;
    const bool ok = std::fwrite(hdr, 4, 3, f) == 3 &&
                    std::fwrite(index.data(), 1, index.size(), f) == index.size() &&
                    std::fwrite(&dummy, 4, 1, f) == 1;
    std::fclose(f);
    return ok;
}

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void) cudaGetLastError();
        std::printf("dflash2_clear_deferred_test: no device, skipped\n");
        return 77;
    }

    long pid = 0;
#ifndef _WIN32
    pid = static_cast<long>(::getpid());
#endif
    const auto pack_path = std::filesystem::temp_directory_path() /
                           ("strata_df2_clear_deferred_" + std::to_string(pid) + ".pack");
    TempFileGuard guard{pack_path};
    if (!write_min_df2p(pack_path.string())) {
        std::fprintf(stderr, "failed to write synthetic pack\n");
        return 1;
    }

    std::string err;
    strata::core::Dflash2Drafter src;
    strata::core::Dflash2Drafter dst;
    if (!src.load(pack_path.string(), 0, err)) {
        std::fprintf(stderr, "src.load failed: %s\n", err.c_str());
        return 1;
    }
    if (!dst.clone_alloc(src, err)) {
        std::fprintf(stderr, "dst.clone_alloc failed: %s\n", err.c_str());
        return 1;
    }

    // 1. reset() clears held deferred rows.
    CHECK(src.defer_rows(100, 3, err) != nullptr);
    CHECK(src.has_deferred());
    CHECK(src.deferred_hi() == 103);
    src.reset();
    CHECK(!src.has_deferred());
    CHECK(src.deferred_hi() == 0);

    // 2. copy_state_from() clears destination stale deferred rows.
    CHECK(dst.defer_rows(200, 4, err) != nullptr);
    CHECK(dst.has_deferred());
    CHECK(dst.deferred_hi() == 204);
    CHECK(dst.copy_state_from(src, err));
    CHECK(!dst.has_deferred());
    CHECK(dst.deferred_hi() == 0);

    // 3. copy_state_from() does not inherit or preserve deferred state when src also deferred rows.
    CHECK(src.defer_rows(300, 2, err) != nullptr);
    CHECK(src.has_deferred());
    CHECK(dst.defer_rows(400, 1, err) != nullptr);
    CHECK(dst.copy_state_from(src, err));
    CHECK(!dst.has_deferred());
    CHECK(dst.deferred_hi() == 0);

    // 4. Subsequent defer_rows() starts cleanly from the new position.
    CHECK(dst.defer_rows(500, 2, err) != nullptr);
    CHECK(dst.has_deferred());
    CHECK(dst.deferred_hi() == 502);

    if (g_fail != 0) {
        std::fprintf(stderr, "dflash2_clear_deferred_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("dflash2_clear_deferred_test: ok\n");
    return 0;
}
