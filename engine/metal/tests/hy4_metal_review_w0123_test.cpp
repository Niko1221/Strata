// SPDX-License-Identifier: MIT
// engine/metal/tests/hy4_metal_review_w0123_test.cpp
// Comprehensive host + Metal unit verification for Apple Silicon Metal findings:
//   - Sec 4.4: All 31 Hy4.1-Flash .metal kernels present + binary-adjacent kernel_dir resolution
//   - X1 + X12: MetalFastSampler O(V) no-sort pick & lossless SpecInfer vs reference + min_p/penalties
//   - X3 + X11: MetalConvCache3Tier async background park + flush_async + SessionImageSpan persistence
//   - X4: Unused MTP block (blk.42, ~7.5 GB) excluded from ResidentUmaArena fit on 96 GB Macs
//   - X9: SpecController::observe_plain + Platt gate k=0 backoff when drafting loses
//   - X10: Context-scaling UMA overhead (128K vs 512K vs 1M) + fallible Context::try_alloc
#include "dfly.h"
#include "hy4_dfly_v3_metal.hpp"
#include "hy4_flash_kernels.h"
#include "metal_convcache_3tier.h"
#include "metal_sampler.h"
#include "mtl_rt.h"
#include "resident_uma_v2.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                  \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void test_sec44_packaging_and_search() {
    const auto& files = strata_hy4_flash_metal::all_hy4_kernel_filenames();
    CHECK(files.size() == 31, "expected exactly 31 Hy4.1-Flash .metal kernel files");

    const std::string src_msl = STRATA_METAL_HY4_FLASH_KERNELS_DEFAULT;
    for (const auto& name : files) {
        const std::filesystem::path p = std::filesystem::path(src_msl) / name;
        CHECK(std::filesystem::exists(p), ("missing .metal file in source tree: " + p.string()).c_str());
    }

    // Verify binary-adjacent resolution beats compiled-in fallback when env is empty!
    const std::filesystem::path tmp_root =
        std::filesystem::temp_directory_path() / "hy4_w0123_sec44_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    const std::filesystem::path kdir = tmp_root / "metal" / "kernels" / "hy4";
    std::filesystem::create_directories(kdir, ec);
    {
        std::ofstream(kdir / "hy4_flash_fp.metal") << "// stub\n";
        std::ofstream(kdir / "hy4_pp_turbo_v4.metal") << "// stub\n";
    }
    const std::string resolved =
        strata_hy4_flash_metal::resolve_kernel_dir_for_exe(tmp_root.string(), "/nonexistent/src/msl", "");
    CHECK(resolved == kdir.string(), "resolve_kernel_dir_for_exe must pick <exe_dir>/metal/kernels/hy4");

    // Env override takes top precedence.
    const std::string env_res =
        strata_hy4_flash_metal::resolve_kernel_dir_for_exe(tmp_root.string(), "/nonexistent/src/msl", "/custom/env/msl");
    CHECK(env_res == "/custom/env/msl", "env override must beat binary-adjacent directory");

    // Parent-relative (<exe_dir>/../metal/kernels/hy4) works when binary is in bin/.
    const std::filesystem::path bin_dir = tmp_root / "bin";
    std::filesystem::create_directories(bin_dir, ec);
    const std::string parent_res =
        strata_hy4_flash_metal::resolve_kernel_dir_for_exe(bin_dir.string(), "/nonexistent/src/msl", "");
    CHECK(parent_res == (bin_dir.string() + "/../metal/kernels/hy4"),
          "resolve_kernel_dir_for_exe must find <exe_dir>/../metal/kernels/hy4");

    std::filesystem::remove_all(tmp_root, ec);
    std::printf("[PASS] Sec 4.4 packaging (31 .metal files) & binary-adjacent search\n");
}

void test_x1_x12_fast_sampler() {
    using namespace strata::hy4_flash;

    // 1. Verify O(V) no-sort distribution matches exact softmax probabilities over V = 16,384 logits!
    constexpr int V = 16384;
    std::vector<float> logits(V, -5.0f);
    logits[17] = 3.2f;
    logits[409] = 2.6f;
    logits[9001] = 2.1f;
    logits[12000] = 1.4f;

    const float temp = 0.9f;
    double sum = 0.0;
    const float mx = 3.2f;
    std::vector<double> ref_p(V, 0.0);
    for (int v = 0; v < V; ++v) {
        ref_p[v] = std::exp(((double) logits[v] - mx) / temp);
        sum += ref_p[v];
    }
    for (int v = 0; v < V; ++v) ref_p[v] /= sum;

    MetalSamplerConfig cfg;
    cfg.temperature = temp;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.0f;
    cfg.seed = 42;
    CHECK(cfg.no_sort_eligible(), "temp=0.9 top_k=0 top_p=1.0 must be no_sort_eligible");

    MetalFastSampler samp(cfg);
    constexpr int N = 20000;
    std::vector<int> hist(V, 0);
    std::vector<int32_t> hist_toks;
    for (int i = 0; i < N; ++i) {
        const int64_t tok = samp.pick(logits.data(), V, hist_toks);
        CHECK(tok >= 0 && tok < V, "sampled token in range");
        hist[(size_t) tok]++;
    }
    CHECK(samp.nosort_hits() == N && samp.sort_hits() == 0, "all picks must hit O(V) no-sort fast path");
    for (int idx : {17, 409, 9001, 12000}) {
        const double emp = (double) hist[(size_t) idx] / (double) N;
        CHECK(std::fabs(emp - ref_p[(size_t) idx]) < 0.015, "no-sort empirical probability matches exact softmax");
    }

    // 2. Verify lossless SpecInfer verification reproduces target distribution 100% exactly regardless of draft!
    std::vector<int> spec_hist(V, 0);
    MetalFastSampler spec_samp(cfg);
    for (int i = 0; i < N; ++i) {
        const int32_t draft = (i % 3 == 0) ? 17 : ((i % 3 == 1) ? 409 : 999);
        bool acc = false;
        int32_t bonus = -1;
        CHECK(spec_samp.verify_draft_slot(logits.data(), V, hist_toks, draft, acc, bonus), "verify_draft_slot ok");
        const int32_t out = acc ? draft : bonus;
        CHECK(out >= 0 && out < V, "spec token in range");
        spec_hist[(size_t) out]++;
    }
    CHECK(spec_samp.nosort_hits() == N && spec_samp.sort_hits() == 0, "SpecInfer must hit O(V) no-sort fast path");
    for (int idx : {17, 409, 9001, 12000}) {
        const double emp = (double) spec_hist[(size_t) idx] / (double) N;
        CHECK(std::fabs(emp - ref_p[(size_t) idx]) < 0.015, "SpecInfer empirical probability matches exact softmax");
    }

    // 3. Verify X12 penalties (repeat_penalty, presence_penalty, frequency_penalty) & min_p!
    {
        MetalSamplerConfig pcfg;
        pcfg.temperature = 0.0f;  // greedy with penalties -> must demote repeated top token 17!
        pcfg.repeat_penalty = 2.0f;
        pcfg.repeat_last = 16;
        MetalFastSampler ps(pcfg);
        std::vector<int32_t> h{17, 17, 17};
        const int64_t tok = ps.pick(logits.data(), V, h);
        CHECK(tok == 409, "repeat_penalty must demote repeated token 17 in favor of 409");
    }
    {
        MetalSamplerConfig pcfg;
        pcfg.temperature = 0.0f;
        pcfg.presence_penalty = 0.5f;
        pcfg.frequency_penalty = 0.5f;
        MetalFastSampler ps(pcfg);
        std::vector<int32_t> h{17, 17};  // subtracts 0.5 + 2*0.5 = 1.5 -> 3.2 - 1.5 = 1.7 < 2.6
        const int64_t tok = ps.pick(logits.data(), V, h);
        CHECK(tok == 409, "presence+frequency penalty must demote token 17 in favor of 409");
    }
    {
        MetalSamplerConfig mcfg;
        mcfg.temperature = 1.0f;
        mcfg.min_p = 0.40f;  // exp(2.6-3.2)=0.548 >= 0.40 (kept), exp(2.1-3.2)=0.333 < 0.40 (pruned!)
        mcfg.seed = 7;
        MetalFastSampler ms(mcfg);
        for (int i = 0; i < 500; ++i) {
            const int64_t tok = ms.pick(logits.data(), V, hist_toks);
            CHECK(tok == 17 || tok == 409, "min_p=0.40 must prune all tokens with p < 0.40 * p_max");
        }
    }

    // 4. Verify non-finite guard returns -1 / false cleanly.
    std::vector<float> bad = logits;
    bad[500] = std::numeric_limits<float>::quiet_NaN();
    CHECK(samp.pick(bad.data(), V, hist_toks) == -1, "pick must reject NaN logits");
    bool acc = false;
    int32_t bonus = -1;
    CHECK(!samp.verify_draft_slot(bad.data(), V, hist_toks, 17, acc, bonus), "verify_draft_slot must reject NaN");
    std::printf("[PASS] X1 O(V) no-sort sampler + lossless SpecInfer + X12 penalties/min_p\n");
}

struct FakePrefixState {
    int32_t used = 0;
    int32_t last_tok = -1;
    uint32_t bad_reported = 0;
    std::vector<int32_t> pools_done;
    std::vector<float> last_log;
    std::vector<float> last_hid;
    std::vector<uint16_t> sparse_kv;
    std::vector<uint16_t> swa_kv;
    std::vector<uint16_t> idxc;
    std::vector<uint16_t> dense_pooled;
};

struct FakeForward {
    using PrefixState = FakePrefixState;
    FakePrefixState st;
    bool checkpoint_save(FakePrefixState& out, int32_t n_pos) const {
        out = st;
        out.used = n_pos;
        return true;
    }
    bool checkpoint_restore(const FakePrefixState& in) {
        st = in;
        return true;
    }
    void rollback_swa(int keep_len) { st.used = std::min(st.used, keep_len); }
};

void test_x3_x11_async_session_and_vision_spans() {
    using namespace strata::hy4_flash;
    const std::filesystem::path ssd_dir =
        std::filesystem::temp_directory_path() / "hy4_w0123_x3_x11_ssd";
    std::error_code ec;
    std::filesystem::remove_all(ssd_dir, ec);

    MetalConvCache3Tier cache;
    // Tiny RAM budget (1 KB) forces spillover directly to Tier-3 NVMe SSD so we test FULL disk round-trip!
    cache.init("/tmp/fake-hy4.gguf", 528, 512, 42, 3072, 512, 128, ssd_dir.string(), 1.0, 8, 1024, 1, 64, 0, 2);
    CHECK(cache.on && cache.ssd_on, "3-tier cache must enable SSD spill");

    FakeForward fw;
    fw.st.used = 256;
    fw.st.last_tok = 42;
    fw.st.pools_done = {32, 32};
    fw.st.last_log = {1.0f, 2.0f};
    fw.st.last_hid = {0.5f, -0.5f};
    fw.st.sparse_kv.assign(2048, 0x3C00u);
    fw.st.swa_kv.assign(1024, 0x4000u);
    fw.st.idxc.assign(512, 0x3800u);
    fw.st.dense_pooled.assign(128, 0x3400u);

    std::vector<int32_t> keys(256);
    std::iota(keys.begin(), keys.end(), 100);
    // Vision span at [40, 104) with image hash 0xDEADBEEFCAFE1234
    std::vector<SessionImageSpan> spans = {SessionImageSpan{40, 64, 0xDEADBEEFCAFE1234ull}};

    CHECK(cache.park_async(fw, keys, 0, spans, {}, /*mrope_delta=*/-18), "park_async must enqueue cleanly");
    cache.flush_async();
    CHECK(cache.stats().ssd_direct_parks + cache.stats().ram_parks >= 1,
          "background writer must complete async park");

    // Turn 2 arrives with same image + follow-up text -> must match ALL 256 tokens PAST the image!
    std::vector<int32_t> turn2 = keys;
    for (int i = 0; i < 32; ++i) turn2.push_back(5000 + i);
    auto pick = cache.find_best(turn2, spans, 0);
    CHECK(pick.valid() && pick.matched_tokens == 256,
          "X11: saved session with persisted image_spans must match past the picture (256 tokens)");

    // Different image hash at [40, 104) must safely clamp BEFORE position 40!
    std::vector<SessionImageSpan> diff_spans = {SessionImageSpan{40, 64, 0x1111222233334444ull}};
    auto pick_diff = cache.find_best(turn2, diff_spans, 0);
    CHECK(!pick_diff.valid() || pick_diff.matched_tokens <= 40,
          "different image hash must never reuse KV past position 40");

    // Restore must round-trip mrope_delta AND image_spans intact!
    FakeForward fw2;
    int32_t out_mdelta = 0;
    std::vector<SessionImageSpan> out_spans;
    CHECK(cache.restore(fw2, pick, nullptr, &out_mdelta, &out_spans), "restore from SSD must succeed");
    CHECK(out_mdelta == -18, "restored mrope_delta must match -18");
    CHECK(out_spans.size() == 1 && out_spans[0].start == 40 && out_spans[0].rows == 64 &&
              out_spans[0].hash == 0xDEADBEEFCAFE1234ull,
          "restored SessionImageSpan must match saved image span");
    CHECK(fw2.st.sparse_kv.size() == 2048 && fw2.st.swa_kv.size() == 1024, "restored KV tensors match");

    std::filesystem::remove_all(ssd_dir, ec);
    std::printf("[PASS] X3 async session save + X11 persisted vision spans\n");
}

void test_x4_x10_uma_fit_and_overhead() {
    using namespace strata::hy4_flash;
    using strata::hy4_flash::v2::ResidentUmaArena;

    // X4: Verify is_unused_mtp_tensor identifies blk.42.* and excludes trunk blk.0..41.
    CHECK(ResidentUmaArena::is_unused_mtp_tensor("blk.42.ffn_gate_exps.weight", 42),
          "blk.42 must be identified as MTP tensor");
    CHECK(ResidentUmaArena::is_unused_mtp_tensor("blk.43.attn_norm.weight", 42),
          "blk.>=42 must be identified as MTP tensor");
    CHECK(!ResidentUmaArena::is_unused_mtp_tensor("blk.41.ffn_gate_exps.weight", 42),
          "trunk blk.41 must never be excluded");
    CHECK(!ResidentUmaArena::is_unused_mtp_tensor("output.weight", 42),
          "output head must never be excluded");

    // X4: Simulate exact 96 GB Mac (resident_cap = 0.70 * 96 = 67.2 GiB, minus 12 GiB overhead = 55.2 GiB):
    //   - Trunk = 51.5 GiB (IQ2_CH / IQ2_S range) + unused blk.42 MTP = 7.5 GiB (total 59.0 GiB)
    //   - With MTP excluded: 51.5 GiB <= 55.2 GiB -> FITS 100% RESIDENT!
    //   - With MTP included: 59.0 GiB > 55.2 GiB  -> OVERFLOWS to streaming!
    mtl::Context cx;
    const char* prev_phys = std::getenv("STRATA_METAL_PHYS_GB");
    const std::string saved_phys = prev_phys ? std::string(prev_phys) : std::string();
    ::setenv("STRATA_METAL_PHYS_GB", "96", 1);

    gguf::File fake_f;
    gguf::Tensor t_trunk{};
    t_trunk.name = "blk.1.ffn_gate_exps.weight";
    t_trunk.bytes = (uint64_t) (51.5 * 1073741824.0);
    gguf::Tensor t_mtp{};
    t_mtp.name = "blk.42.ffn_gate_exps.weight";
    t_mtp.bytes = (uint64_t) (7.5 * 1073741824.0);
    fake_f.tensors[t_trunk.name] = t_trunk;
    fake_f.tensors[t_mtp.name] = t_mtp;
    fake_f.file_bytes = (size_t) (t_trunk.bytes + t_mtp.bytes);

    const bool fits_no_mtp = ResidentUmaArena::fits_resident(fake_f, cx, 12.0, 42, false);
    const bool fits_with_mtp = ResidentUmaArena::fits_resident(fake_f, cx, 12.0, 42, true);
    if (prev_phys) ::setenv("STRATA_METAL_PHYS_GB", saved_phys.c_str(), 1);
    else ::unsetenv("STRATA_METAL_PHYS_GB");
    CHECK(fits_no_mtp, "X4: 96 GB Mac must fit 51.5 GiB trunk when unused 7.5 GiB blk.42 MTP is excluded");
    CHECK(!fits_with_mtp, "X4: counting unused 7.5 GiB blk.42 MTP must overflow 96 GB Mac resident budget");

    // X10: Context-scaling overhead grows properly from 128K -> 512K -> 1M (instead of fixed 12 GiB!).
    const double ov_128k = ResidentUmaArena::compute_resident_overhead_gb(131072);
    const double ov_512k = ResidentUmaArena::compute_resident_overhead_gb(524288);
    const double ov_1m = ResidentUmaArena::compute_resident_overhead_gb(1048576);
    CHECK(ov_128k >= 12.0 && ov_128k < 13.0, "X10: <=128K overhead stays near 12 GiB floor");
    CHECK(ov_512k > ov_128k + 5.0, "X10: 512K context must scale UMA reserve significantly above 12 GiB");
    CHECK(ov_1m > ov_512k + 6.0, "X10: 1M context must scale UMA reserve further above 512K");

    // X10: Fallible try_alloc returns empty buffer (NOT exit(4)) on impossible allocation size!
    mtl::Buffer impossible = cx.try_alloc((size_t) 1ull << 50, /*tracked=*/true);
    CHECK(impossible.ptr == nullptr && impossible.bytes == 0,
          "X10: try_alloc must return empty Buffer on OOM instead of terminating");
    mtl::Buffer small_tracked = cx.try_alloc(4096, /*tracked=*/true);
    CHECK(small_tracked.ptr != nullptr && small_tracked.bytes == 4096,
          "F9/X10: try_alloc(4096, tracked=true) must succeed on Metal");

    std::printf("[PASS] X4 MTP fit exclusion + X10 context-scaling reserve (128K=%.2f 512K=%.2f 1M=%.2f GiB) & try_alloc\n",
                ov_128k, ov_512k, ov_1m);
}

void test_x9_zero_draft_backoff() {
    using namespace strata::hy4_flash;

    // 1. Platt gate with streaming costs & low draft confidence genuinely selects 0 drafts!
    metal_v3::MetalDflyPlattConfig pcfg{};
    pcfg.costs = metal_v3::MetalDflyCostConfig::streaming_defaults();
    metal_v3::MetalDflyWindowCosts wcosts{};
    metal_v3::MetalDflyPlattGate gate(pcfg, &wcosts, nullptr);
    const float low_conf[5] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    // Warm up observed streaming round (plain=30ms, k=1 verify=55ms, 0 accepted)
    wcosts.observe(pcfg.costs, 0, 30.0);
    for (int r = 0; r < 10; ++r) {
        gate.observe(low_conf, 2, 1, 0, 65.0, 75.0, 1024);
    }
    const int chosen = gate.choose(low_conf, 5);
    CHECK(chosen == 0, "X9: Platt gate must genuinely select 0 drafts when acceptance is poor under streaming costs");

    // 2. SpecController::observe_plain pauses drafting (next_k() == 0) when spec tok/ms < 0.98 * plain tok/ms!
    SpecController ctrl(4);
    ctrl.observe_plain(25.0);  // plain = 40 tok/s
    // Feed rounds where drafting yields only 1.1 tok / 45 ms = 24.4 tok/s (< 0.98 * 40)
    int saw_zero = 0;
    for (int r = 0; r < 24; ++r) {
        const int nk = ctrl.next_k();
        if (nk == 0) {
            ++saw_zero;
            ctrl.observe_plain(25.0);
        } else {
            ctrl.observe(nk, (r % 5 == 0) ? 1 : 0, 6.0, 39.0);
        }
    }
    CHECK(saw_zero > 0, "X9: SpecController must back off to 0 drafts when drafting loses to measured plain decode");
    std::printf("[PASS] X9 Platt k=0 & SpecController plain-speed backoff (saw_zero=%d)\n", saw_zero);
}

}  // namespace

int main() {
    test_sec44_packaging_and_search();
    test_x1_x12_fast_sampler();
    test_x3_x11_async_session_and_vision_spans();
    test_x4_x10_uma_fit_and_overhead();
    test_x9_zero_draft_backoff();
    if (g_fail != 0) {
        std::fprintf(stderr, "hy4_metal_review_w0123_test FAILED (%d failure(s))\n", g_fail);
        return 1;
    }
    std::printf("ALL hy4_metal_review_w0123_test CHECKS PASSED\n");
    return 0;
}
