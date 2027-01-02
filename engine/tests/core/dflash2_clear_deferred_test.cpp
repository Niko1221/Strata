// Regression test for Dflash2Drafter::copy_state_from() and reset() clearing deferred tap ranges.
// Uses a minimal synthetic DF2P v1 pack; skips with exit code 77 when no CUDA/HIP device is present.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

namespace {

bool write_min_df2p(const std::string& path) {
    constexpr int N = 512, L = 1, NH = 4, NKV = 1, HD = 128, I = 512, GROUP = 16, RANK = 256, VOCAB = 1;
    constexpr int CONV_STRIDE = 4 * (N / GROUP);
    std::string index =
        "cfg hidden 512\n"
        "cfg layers 1\n"
        "cfg heads 4\n"
        "cfg kv_heads 1\n"
        "cfg head_dim 128\n"
        "cfg inter 512\n"
        "cfg window 64\n"
        "cfg rope_theta 10000\n"
        "cfg eps 1e-6\n"
        "cfg conv_group 16\n"
        "cfg rank 256\n"
        "cfg mask_token 0\n"
        "cfg vocab 1\n"
        "cfg taps 0\n";
    uint64_t off = 0;
    auto add_tensor = [&](const std::string& name, const char* dtype, int rows, int cols) {
        const uint64_t ne = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
        uint64_t bytes = 0;
        if (std::strcmp(dtype, "q4_0") == 0) bytes = (ne / 32u) * 18u;
        else if (std::strcmp(dtype, "bf16") == 0) bytes = ne * 2u;
        else bytes = ne * 4u;
        index += "t " + name + " " + dtype + " " + std::to_string(rows) + " " + std::to_string(cols) + " " +
                 std::to_string(off) + " " + std::to_string(bytes) + "\n";
        off = (off + bytes + 15u) & ~uint64_t{15u};
    };
    add_tensor("fc.weight", "q4_0", N, N);
    add_tensor("hidden_norm.weight", "f32", 1, N);
    add_tensor("norm.weight", "f32", 1, N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_tensor(p + "attention_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "attention_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "mlp_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "mlp_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "input_layernorm.weight", "f32", 1, N);
        add_tensor(p + "post_attention_layernorm.weight", "f32", 1, N);
        add_tensor(p + "self_attn.q_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.k_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.q_proj.weight", "q4_0", NH * HD, N);
        add_tensor(p + "self_attn.k_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.v_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.o_proj.weight", "q4_0", N, NH * HD);
        add_tensor(p + "mlp.gate_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.up_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.down_proj.weight", "q4_0", N, I);
    }
    add_tensor("candidate_selector.hidden_projection.weight", "q4_0", RANK, N);
    add_tensor("candidate_selector.predecessor_codebook", "bf16", VOCAB, RANK);
    add_tensor("candidate_selector.successor_codebook", "bf16", VOCAB, RANK);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {0x50324644u, 1u, static_cast<uint32_t>(index.size())};  // "DF2P" LE
    std::vector<uint8_t> zeros(static_cast<size_t>(off), 0u);
    const bool ok = std::fwrite(hdr, 4, 3, f) == 3 &&
                    std::fwrite(index.data(), 1, index.size(), f) == index.size() &&
                    std::fwrite(zeros.data(), 1, zeros.size(), f) == zeros.size();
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

#if defined(STRATA_Q4_LITE)
    // Crossing the ring boundary is a span error, independent of available host memory.
    CHECK(src.defer_rows(2047, 2, err) == nullptr);
    CHECK(err.find("invalid deferred span (pos=2047, rows=2") != std::string::npos);
    CHECK(!src.has_deferred());
    err.clear();
#endif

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

#if defined(STRATA_Q4_LITE)
    // 5. #11933: 64-row paged TapPages::reserve_indexed & clear_indexed with mixed pinned/pageable fallback.
    {
        strata::core::TapPages<2048> ring;
        uint32_t pinned_mask = 0;
        int freed_pinned = 0, freed_pageable = 0;
        constexpr size_t W = 16;
        // Crossing a 64-row page boundary in paged mode must fail span check cleanly.
        float* p0 = ring.reserve_indexed(63, 1, W, true, [&](int slot, size_t bytes) -> float* {
            pinned_mask |= (1u << slot);
            return static_cast<float*>(std::malloc(bytes));
        });
        CHECK(p0 != nullptr);
        CHECK(ring.reserve_indexed(63, 2, W, true, [&](int, size_t) -> float* { return nullptr; }) == nullptr);
        // Second page simulates pinned refusal -> pageable fallback (bit stays 0).
        float* p1 = ring.reserve_indexed(64, 3, W, true, [&](int slot, size_t bytes) -> float* {
            pinned_mask &= ~(1u << slot);
            return static_cast<float*>(std::malloc(bytes));
        });
        CHECK(p1 != nullptr && ring.row(64, W) == p1);
        ring.clear_indexed([&](int slot, float* p) {
            if (pinned_mask & (1u << slot)) ++freed_pinned;
            else ++freed_pageable;
            std::free(p);
        });
        CHECK(freed_pinned == 1 && freed_pageable == 1);
    }
#endif

    if (g_fail != 0) {
        std::fprintf(stderr, "dflash2_clear_deferred_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("dflash2_clear_deferred_test: ok\n");
    return 0;
}
