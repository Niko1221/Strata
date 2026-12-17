// Regression test for Dflash2Drafter::copy_state_from() and reset() clearing deferred tap ranges.
// Uses a minimal synthetic DF2P v1 pack; skips with exit code 77 when no CUDA/HIP device is present.
#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/program/stage_reserve.hpp"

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

namespace strata::core {
// Exercise the actual chunk allocation, copy-on-write and eviction code
// without allocating a stream, device arena or pinned memory.
struct Dflash2LineageTest {
    static void run() {
        using Drafter = Dflash2Drafter;
        const auto* off = std::getenv("STRATA_DF2_RING_LOG");
        const bool enabled = !(off && *off == '0');
        const auto* env = std::getenv("STRATA_DF2_LOG_MIB");
        const auto limit = (uint64_t) ((!env || !*env) ? 256 : std::max(0, std::atoi(env))) << 20;
        const auto budget = Drafter::planned_lineage(131072, 2048, true);
        CHECK(budget.log == (enabled ? 302120960ull : 0));
        CHECK(budget.history == 2 * 524288);
        Drafter growing;
        const int32_t token = 1;
        for (int i = 0; i < 131072; ++i) growing.note_rows(&token, 1, i);
        Drafter::SeenChunks empty;
        CHECK(growing.lineage_bytes(empty).history <= budget.history);
        CHECK(budget.stash == (enabled ? limit : 0));
        CHECK(Drafter::planned_lineage(257, 2048, true).log == (enabled ? 512 * 2305 : 0));
        CHECK(!Drafter::planned_lineage(127, 2048, true).stash);
        const auto cli = Drafter::planned_lineage(131072, 2048, false);
        CHECK(!cli.history && !cli.stash && cli.log == budget.log);
        std::printf("lineage log=%llu history=%llu stash=%llu total=%llu\n",
                    (unsigned long long) budget.log, (unsigned long long) budget.history,
                    (unsigned long long) budget.stash, (unsigned long long) budget.total());

        Drafter main, slot;
        main.N_ = slot.N_ = 512;
        main.log_on_ = slot.log_on_ = true;
        main.cur_.hist.assign(256, 17);
        main.cur_.writable(0, 512).ok[0] = 1;
        slot.copy_log_state_from(main);
        auto parked = main.cur_;
        main.stash_push(std::move(parked));
        Drafter::SeenChunks seen;
        const auto a = main.lineage_bytes(seen), b = slot.lineage_bytes(seen);
        CHECK(a.log == 256 * (512 + 16*4 + 1));
        CHECK(a.stash == main.stash_.front().hist.capacity() * sizeof(int32_t));
        CHECK(b.log == 0 && b.history == slot.cur_.hist.capacity() * sizeof(int32_t));
        CHECK(seen.size() == 1);
        slot.cur_.writable(0, 512).ok[0] = 0;
        main.cur_.writable(0, 512).ok[0] = 0;
        seen.clear();
        const auto c = main.lineage_bytes(seen), d = slot.lineage_bytes(seen);
        CHECK(seen.size() == 3 && c.stash == a.stash + a.log && d.log == a.log);
        CHECK(c.total() + d.total() == a.total() + b.total() + 2 * a.log);
        main.stash_budget_ = a.log;
        main.stash_push(std::move(slot.cur_));
        CHECK(main.stash_.empty() && main.ring_stats.stash_evictions == 2);
    }
};
}  // namespace strata::core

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

int main(int argc, char** argv) {
    strata::core::Dflash2LineageTest::run();
    const bool sizing = argc == 2 && std::strcmp(argv[1], "--sizing-only") == 0;
    int n_dev = 0;
    if (!sizing && (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0)) {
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
    using Drafter = strata::core::Dflash2Drafter;
    Drafter::CloneBytes fp32, bf16;
    CHECK(!Drafter::clone_bytes("", false, 1, fp32, err));
    CHECK(fp32.device == 0 && fp32.pinned == 0);
    CHECK(Drafter::clone_bytes(pack_path.string(), false, 1, fp32, err));
    CHECK(Drafter::clone_bytes(pack_path.string(), true, 1, bf16, err));
    const auto log = std::getenv("STRATA_DF2_RING_LOG");
    CHECK(fp32.pinned == 640 + ((log && *log == '0') ? 0 : 8 * (512 + 16 * 4)));
    CHECK(fp32.pinned == bf16.pinned && fp32.logits == 7 * sizeof(float));
    CHECK(fp32.deferred == 2048 * 512 * sizeof(float) && fp32.deferred == bf16.deferred);
    const auto batch = std::getenv("STRATA_DF2_CTX_BATCH");
    const bool use_batch = !(batch && *batch == '0');
    const bool use_log = !(log && *log == '0');
    const uint64_t context = 64 * (4 * (1 + 128 + 512 + 2 * 128) + 512 + 4 * 16) + 4096 + 4 * 64;
    CHECK(fp32.context_device == (use_batch ? context : 0) +
          (use_log ? (Drafter::kRing + 8) * (512 + 4 * 16 + 4) : 0));
    CHECK(fp32.context_pinned == (use_batch && use_log ? 2 * 64 * (512 + 4 * 16) : 0));
    std::printf("deferred=%llu context_device=%llu context_pinned=%llu\n",
                (unsigned long long) fp32.deferred, (unsigned long long) fp32.context_device,
                (unsigned long long) fp32.context_pinned);
    CHECK(fp32.upload == 512 * 512 / 32 * 18);
    CHECK(fp32.pack > fp32.upload && fp32.pack == bf16.pack);
    const auto solo = strata::program::stage_reserve::df2_budget(fp32.pack, fp32.device, fp32.pinned,
                                                                  fp32.upload, fp32.logits, 0, false);
    CHECK(solo.main_host == fp32.pinned && solo.main_device == fp32.pack + fp32.device);
    CHECK(!solo.slot_device && !solo.slot_host);
    CHECK(fp32.device == bf16.device + 2 * Drafter::kRing * 128 * sizeof(uint16_t));
    const auto both = strata::program::stage_reserve::sessions(1024, 2, fp32.device + fp32.logits);
    CHECK(both == 3 * 1024 + 2 * (fp32.device + 7 * sizeof(float)));
    std::printf("DFlash2 clone FP32=%llu BF16=%llu pinned=%llu logits=%llu upload=%llu two-slot=%lld\n",
                (unsigned long long) fp32.device, (unsigned long long) bf16.device, (unsigned long long) fp32.pinned,
                (unsigned long long) fp32.logits, (unsigned long long) fp32.upload, (long long) both);
    if (sizing) return g_fail ? 1 : 0;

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

    CHECK(src.vram_bytes() == fp32.pack + dst.vram_bytes());
    CHECK(dst.vram_bytes() == (strata::kernels::df2_bf16_ring_supported() ? bf16.device : fp32.device));

    CHECK(src.pinned_bytes() == fp32.pinned && dst.pinned_bytes() == fp32.pinned);

    // 1. reset() clears held deferred rows.
    CHECK(src.defer_rows(100, 3, err) != nullptr);
    CHECK(src.has_deferred());
    CHECK(src.deferred_hi() == 103);
    src.reset();
    CHECK(src.pinned_bytes() == fp32.pinned + fp32.deferred);
    CHECK(!src.has_deferred());
    CHECK(src.deferred_hi() == 0);

    // 2. copy_state_from() clears destination stale deferred rows.
    CHECK(dst.defer_rows(200, 4, err) != nullptr);
    CHECK(dst.has_deferred());
    CHECK(dst.pinned_bytes() == fp32.pinned + fp32.deferred);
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
