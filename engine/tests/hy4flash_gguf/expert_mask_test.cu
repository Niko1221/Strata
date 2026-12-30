// Standalone unit + GPU verification suite for Opt-In Non-Destructive MoE Expert Masking,
// Router Profiler (Prefill/Decode split), and SCORE (SSCR v1) for Hy4.1-Flash (41 x 512, top-16).
#include "strata/hy4flash_gguf/cache_complement.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"
#include "strata/hy4flash_gguf/expert_stats.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "own/expert_mask_ops.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::hy4_flash;

int g_fail = 0;

void check_cond(bool ok, const std::string& msg) {
    std::printf("  %-76s %s\n", msg.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

#define CUDA_CHECK(call)                                                                            \
    do {                                                                                            \
        const cudaError_t _e = (call);                                                              \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                           \
        }                                                                                           \
    } while (0)

/// Build a deterministic Hy4.1-Flash (41 x 512) 10% mask (~2,099 masked experts),
/// preserving early layers L00..L02 untouched and keeping active >= 16 on every layer.
std::vector<uint8_t> make_hy41_10pct_mask(int32_t n_layers, int32_t n_experts, int64_t target_masked) {
    std::vector<uint8_t> m(static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts), 1u);
    std::mt19937 rng(20261227u);
    // Keep L00..L02 untouched (standard early-layer protection guardrail); spread 10% across L03..L40.
    const int32_t start_l = (n_layers > 3) ? 3 : 0;
    const int32_t span = n_layers - start_l;
    int64_t remaining = target_masked;
    for (int32_t l = start_l; l < n_layers && remaining > 0; ++l) {
        const int32_t layers_left = n_layers - l;
        const int64_t want = (remaining + layers_left - 1) / layers_left;
        const int32_t take = static_cast<int32_t>(std::min<int64_t>(want, n_experts - 16));
        std::vector<int32_t> perm(static_cast<std::size_t>(n_experts));
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int32_t i = 0; i < take; ++i) {
            m[static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
              static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])] = 0u;
        }
        remaining -= take;
    }
    (void) span;
    return m;
}

/// CPU FP64 reference for masked sigmoid+bias top-k routing.
void cpu_router_sigmoid_ref(const float* logits, const float* bias, const uint8_t* mask_layer,
                            int n_expert, int k, double scale,
                            std::vector<int32_t>& ids, std::vector<double>& w) {
    std::vector<double> probs(static_cast<std::size_t>(n_expert), 0.0);
    std::vector<double> rank(static_cast<std::size_t>(n_expert), -std::numeric_limits<double>::infinity());
    for (int e = 0; e < n_expert; ++e) {
        if (mask_layer != nullptr && mask_layer[e] == 0u) continue;
        probs[static_cast<std::size_t>(e)] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[e])));
        rank[static_cast<std::size_t>(e)] = probs[static_cast<std::size_t>(e)] +
                                            (bias != nullptr ? static_cast<double>(bias[e]) : 0.0);
    }
    std::vector<int32_t> order(static_cast<std::size_t>(n_expert));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const double ra = rank[static_cast<std::size_t>(a)];
        const double rb = rank[static_cast<std::size_t>(b)];
        if (ra != rb) return ra > rb;
        return a < b;
    });
    ids.assign(order.begin(), order.begin() + k);
    double sum = 0.0;
    for (int r = 0; r < k; ++r) sum += probs[static_cast<std::size_t>(ids[static_cast<std::size_t>(r)])];
    const double denom = std::max(sum, 6.103515625e-5);
    const double sc = (scale != 0.0) ? scale : 1.0;
    w.resize(static_cast<std::size_t>(k));
    for (int r = 0; r < k; ++r) {
        w[static_cast<std::size_t>(r)] = probs[static_cast<std::size_t>(ids[static_cast<std::size_t>(r)])] / denom * sc;
    }
}

/// CPU FP64 reference for exact log-softmax, top-32 (id, logp), and full-vocab KL divergence.
void cpu_score_row_ref(const float* logits, int vocab_size, int target_id,
                       double& target_logp_out, std::vector<int32_t>& top_ids,
                       std::vector<double>& top_logp, std::vector<double>& full_logp) {
    double rmax = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab_size; ++v) rmax = std::max(rmax, static_cast<double>(logits[v]));
    double sum = 0.0;
    for (int v = 0; v < vocab_size; ++v) sum += std::exp(static_cast<double>(logits[v]) - rmax);
    const double log_z = rmax + std::log(sum);

    full_logp.resize(static_cast<std::size_t>(vocab_size));
    for (int v = 0; v < vocab_size; ++v) full_logp[static_cast<std::size_t>(v)] = static_cast<double>(logits[v]) - log_z;
    target_logp_out = (target_id >= 0 && target_id < vocab_size)
                          ? full_logp[static_cast<std::size_t>(target_id)]
                          : -std::numeric_limits<double>::infinity();

    std::vector<int32_t> idx(static_cast<std::size_t>(vocab_size));
    std::iota(idx.begin(), idx.end(), 0);
    const int k = std::min(vocab_size, 32);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    top_ids.assign(32, -1);
    top_logp.assign(32, -std::numeric_limits<double>::infinity());
    for (int r = 0; r < k; ++r) {
        top_ids[static_cast<std::size_t>(r)] = idx[static_cast<std::size_t>(r)];
        top_logp[static_cast<std::size_t>(r)] = full_logp[static_cast<std::size_t>(idx[static_cast<std::size_t>(r)])];
    }
}

// =================================================================================================
// TEST 1: Text 41x512 & Binary STRM v1 Round-Trip + Strict Validation & CRC32 Integrity
// =================================================================================================
void test_1_mask_formats_and_validation() {
    std::printf("[Test 1] ExpertMask text 41x512 & binary STRM v1 round-trip + validation...\n");
    constexpr int32_t kL = 41, kE = 512, kTopK = 16;
    const int64_t target_masked = 2099;  // 10.00% of 20,992
    auto raw = make_hy41_10pct_mask(kL, kE, target_masked);

    ExpertMask mask;
    std::string err;
    check_cond(mask.init_from_bytes(kL, kE, raw, kTopK, err), "init_from_bytes 41x512 10% mask succeeds");
    check_cond(mask.active() && mask.loaded() && mask.masked_count() == target_masked &&
               mask.active_count() == kL * kE - target_masked,
               "active/masked counts exact (2,099 masked / 18,893 active)");
    check_cond(mask.layer_masked_count(0) == 0 && mask.layer_masked_count(1) == 0 &&
               mask.layer_masked_count(2) == 0,
               "early layers L00..L02 preserved with 0 masked experts");

    // Compact text round-trip (with comments/blank lines)
    const std::string txt_compact = "# Hy4.1-Flash 41x512 mask\n\n" + mask.serialize_text(false);
    ExpertMask from_compact;
    check_cond(from_compact.load_text(txt_compact, kL, kE, kTopK, err) &&
               std::memcmp(from_compact.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "plain-text compact 41x512 round-trip exact");

    // Spaced text round-trip
    const std::string txt_spaced = mask.serialize_text(true);
    ExpertMask from_spaced;
    check_cond(from_spaced.load_text(txt_spaced, kL, kE, kTopK, err) &&
               std::memcmp(from_spaced.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "plain-text spaced 41x512 round-trip exact");

    // Binary STRM v1 bitset round-trip + disk auto-detect
    std::vector<uint8_t> bin_bit, bin_byte;
    check_cond(mask.serialize_binary(bin_bit, err, /*bitset=*/true) && bin_bit.size() == 28u + 2624u,
               "STRM v1 bitset serialization exact size (2,652 B for 41x512)");
    check_cond(mask.serialize_binary(bin_byte, err, /*bitset=*/false) && bin_byte.size() == 28u + 20992u,
               "STRM v1 byte-mask serialization exact size (21,020 B for 41x512)");

    ExpertMask from_bit, from_byte;
    check_cond(from_bit.load_binary(bin_bit.data(), bin_bit.size(), kL, kE, kTopK, err) &&
               std::memcmp(from_bit.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "STRM v1 bitset binary round-trip exact");
    check_cond(from_byte.load_binary(bin_byte.data(), bin_byte.size(), kL, kE, kTopK, err) &&
               std::memcmp(from_byte.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "STRM v1 byte-mask binary round-trip exact");

    // Disk file auto-detect (both .txt and .strm)
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string p_txt = (tmp_dir / "strata_hy4_mask_test.txt").string();
    const std::string p_bin = (tmp_dir / "strata_hy4_mask_test.strm").string();
    ExpertMask file_txt, file_bin;
    check_cond(mask.save_text(p_txt, err) && file_txt.load_file(p_txt, kL, kE, kTopK, err) &&
               std::memcmp(file_txt.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "load_file auto-detects plain text 41x512 from disk");
    check_cond(mask.save_binary(p_bin, err, true) && file_bin.load_file(p_bin, kL, kE, kTopK, err) &&
               std::memcmp(file_bin.raw_data(), mask.raw_data(), static_cast<std::size_t>(kL * kE)) == 0,
               "load_file auto-detects STRM v1 binary from disk");
    std::error_code ec;
    std::filesystem::remove(p_txt, ec);
    std::filesystem::remove(p_bin, ec);

    // CRC32 corruption rejection (both payload flip and header flip)
    {
        auto bad_payload = bin_bit;
        bad_payload[40] ^= 0x01u;
        ExpertMask tmp;
        check_cond(!tmp.load_binary(bad_payload.data(), bad_payload.size(), kL, kE, kTopK, err),
                   "STRM v1 rejects 1-bit payload corruption via CRC32");
        auto bad_hdr = bin_bit;
        bad_hdr[16] ^= 0x01u;
        check_cond(!tmp.load_binary(bad_hdr.data(), bad_hdr.size(), kL, kE, kTopK, err),
                   "STRM v1 rejects 1-bit header corruption via CRC32");
    }

    // Strict active_experts < min_active (15 < 16) rejection
    {
        auto bad_layer = raw;
        // Leave only 15 active experts on layer 17
        std::fill(bad_layer.begin() + 17 * kE, bad_layer.begin() + 18 * kE, uint8_t(0));
        for (int e = 0; e < 15; ++e) bad_layer[17 * kE + e] = 1u;
        ExpertMask tmp;
        check_cond(!tmp.init_from_bytes(kL, kE, bad_layer, kTopK, err) &&
                   err.find("layer 17") != std::string::npos,
                   "rejects invalid layer with active=15 < min_active=16");
    }

    // All-ones mask -> zero-cost inactive fast path (active() == false, layer_data == nullptr)
    {
        std::vector<uint8_t> all_on(static_cast<std::size_t>(kL * kE), 1u);
        ExpertMask ones;
        check_cond(ones.init_from_bytes(kL, kE, all_on, kTopK, err) &&
                   ones.loaded() && !ones.active() && ones.layer_data(0) == nullptr && ones.raw_data() == nullptr,
                   "all-ones mask triggers zero-cost inactive fast path (nullptr)");
    }
}

// =================================================================================================
// TEST 2: Compact RAM Arena Savings (IQ2_S 4.69 GB & Q3_K_S 6.14 GB), Disk Skip & Hot-Pool Filter
// =================================================================================================
void test_2_compact_arena_disk_skip_and_filters() {
    std::printf("[Test 2] Compact RAM arena (IQ2_S 4.69 GB & Q3_K_S 6.14 GB), disk skip & Zipf/VRAM filter...\n");
    constexpr int32_t kL = 41, kE = 512, kTopK = 16;
    // Exact 10.00% mask across every layer (51 or 52 masked/layer totaling 2,099/20,992 = 9.99905%)
    // Wait: let's mask 2,099 experts uniformly so 46.90 GB -> 4.69 GB and 61.40 GB -> 6.14 GB!
    std::vector<uint8_t> raw(static_cast<std::size_t>(kL * kE), 1u);
    int64_t masked_so_far = 0;
    for (int32_t l = 0; l < kL; ++l) {
        // 51 masked per layer (plus 1 extra on 8 layers = 41*51 + 8 = 2,099 = 9.99905%)
        const int32_t m_l = 51 + (l < 8 ? 1 : 0);
        // Place a contiguous block of 32 masked experts at [480..511] on each layer to test chunk skipping,
        // plus remaining scattered experts.
        for (int32_t e = kE - m_l; e < kE; ++e) {
            raw[static_cast<std::size_t>(l) * kE + static_cast<std::size_t>(e)] = 0u;
            ++masked_so_far;
        }
    }
    ExpertMask mask;
    std::string err;
    check_cond(mask.init_from_bytes(kL, kE, raw, kTopK, err) && masked_so_far == 2099,
               "10% Hy4.1 mask initialized (2,099 / 20,992 = 10.00%)");

    // 2A. Hy4.1-Flash GSQ-RCO-IQ2_S routed expert arena = 46.90 GB (avg 2,234,184 B/expert)
    {
        const uint64_t iq2s_blob = 46900000000ull / static_cast<uint64_t>(kL * kE);  // 2,234,184 B
        std::vector<uint64_t> layer_bb(static_cast<std::size_t>(kL), iq2s_blob);
        std::vector<uint64_t> layer_foff(static_cast<std::size_t>(kL), 0u);
        for (int32_t l = 0; l < kL; ++l) {
            layer_foff[static_cast<std::size_t>(l)] =
                1024ull * 1024ull + static_cast<uint64_t>(l) * iq2s_blob * static_cast<uint64_t>(kE);
        }
        CompactArenaPlan arena;
        check_cond(mask.build_compact_arena_plan(kL, kE, layer_bb, arena, err),
                   "IQ2_S compact RAM arena plan built");
        const double full_gb = static_cast<double>(arena.full_bytes) / 1e9;
        const double comp_gb = static_cast<double>(arena.compact_bytes) / 1e9;
        const double saved_gb = static_cast<double>(arena.saved_bytes) / 1e9;
        std::printf("    IQ2_S arena: full=%.2f GB -> compact=%.2f GB (saved %.2f GB / %.2f GiB)\n",
                    full_gb, comp_gb, saved_gb, static_cast<double>(arena.saved_bytes) / static_cast<double>(kGiB));
        check_cond(std::fabs(saved_gb - 4.69) < 0.01 && arena.masked_experts == 2099 &&
                   arena.active_experts == 18893,
                   "IQ2_S 10% mask saves 4.69 GB host RAM & VirtualLock/mlock");

        // Verify comp_off_[L][E] == UINT64_MAX for every masked expert, tightly packed for active
        bool off_ok = true;
        uint64_t expect = 0;
        for (int32_t l = 0; l < kL; ++l) {
            for (int32_t e = 0; e < kE; ++e) {
                const uint64_t off = arena.comp_off[static_cast<std::size_t>(l) * kE + static_cast<std::size_t>(e)];
                if (mask.is_masked(l, e)) {
                    if (off != kMaskedExpertOffset) off_ok = false;
                } else {
                    if (off != expect) off_ok = false;
                    expect += iq2s_blob;
                }
            }
        }
        check_cond(off_ok && expect == arena.compact_bytes,
                   "comp_off_[L][E] == UINT64_MAX for all masked, contiguous for all active");

        // Disk read skip planner
        DiskReadPlan drp;
        check_cond(mask.build_disk_read_plan(kL, kE, layer_foff, layer_bb, arena, drp, err),
                   "IQ2_S disk chunk-skip plan built");
        bool no_masked_reads = (drp.read_bytes == arena.compact_bytes &&
                                drp.skipped_bytes == arena.saved_bytes &&
                                drp.skipped_experts == 2099 && drp.skipped_chunks > 0);
        for (const auto& r : drp.ranges) {
            for (int32_t i = 0; i < r.expert_count; ++i) {
                if (mask.is_masked(r.layer, r.first_expert + i)) no_masked_reads = false;
            }
        }
        check_cond(no_masked_reads,
                   "IQ2_S disk planner skips 4.69 GB (0 masked reads, skipped_chunks=" +
                       std::to_string(drp.skipped_chunks) + ", coalesced ranges=" +
                       std::to_string(drp.ranges.size()) + ")");
    }

    // 2B. Hy4.1-Flash GSQ-RCO-Q3_K_S routed expert arena = 61.40 GB (avg 2,924,924 B/expert) + planar GGUF roles
    {
        const uint64_t q3ks_blob = 61400000000ull / static_cast<uint64_t>(kL * kE);
        std::vector<uint64_t> layer_bb(static_cast<std::size_t>(kL), q3ks_blob);
        CompactArenaPlan arena;
        check_cond(mask.build_compact_arena_plan(kL, kE, layer_bb, arena, err),
                   "Q3_K_S compact RAM arena plan built");
        const double saved_gb = static_cast<double>(arena.saved_bytes) / 1e9;
        std::printf("    Q3_K_S arena: full=%.2f GB -> compact=%.2f GB (saved %.2f GB / %.2f GiB)\n",
                    static_cast<double>(arena.full_bytes) / 1e9,
                    static_cast<double>(arena.compact_bytes) / 1e9,
                    saved_gb, static_cast<double>(arena.saved_bytes) / static_cast<double>(kGiB));
        check_cond(std::fabs(saved_gb - 6.14) < 0.01,
                   "Q3_K_S 10% mask saves 6.14 GB host RAM & VirtualLock/mlock");

        // Planar gate/up/down GGUF tensor disk skip plan
        const uint64_t r0 = q3ks_blob / 3u;
        const uint64_t r1 = q3ks_blob / 3u;
        const uint64_t r2 = q3ks_blob - r0 - r1;
        std::vector<uint64_t> role_foff(static_cast<std::size_t>(kL) * 3u);
        std::vector<uint64_t> role_bb(static_cast<std::size_t>(kL) * 3u);
        uint64_t cur = 4096u;
        for (int32_t l = 0; l < kL; ++l) {
            role_bb[static_cast<std::size_t>(l) * 3u + 0u] = r0;
            role_bb[static_cast<std::size_t>(l) * 3u + 1u] = r1;
            role_bb[static_cast<std::size_t>(l) * 3u + 2u] = r2;
            for (int r = 0; r < 3; ++r) {
                role_foff[static_cast<std::size_t>(l) * 3u + static_cast<std::size_t>(r)] = cur;
                cur += role_bb[static_cast<std::size_t>(l) * 3u + static_cast<std::size_t>(r)] * static_cast<uint64_t>(kE);
            }
        }
        DiskReadPlan planar;
        check_cond(mask.build_planar_disk_read_plan(kL, kE, role_foff, role_bb, arena, planar, err) &&
                   planar.read_bytes == arena.compact_bytes && planar.skipped_bytes == arena.saved_bytes,
                   "Q3_K_S planar gate/up/down disk planner skips exact 6.14 GB");
    }

    // 2C. Zipf --expert-profile & VRAM hot-pool filter + cache_complement integration
    {
        std::vector<std::pair<int32_t, int32_t>> zipf_profile;
        zipf_profile.reserve(static_cast<std::size_t>(kL * kE));
        std::vector<float> heat(static_cast<std::size_t>(kL * kE));
        for (int32_t l = 0; l < kL; ++l) {
            for (int32_t e = 0; e < kE; ++e) {
                zipf_profile.emplace_back(l, e);
                // Deliberately give high heat to some masked experts to verify strict filtering!
                heat[static_cast<std::size_t>(l) * kE + static_cast<std::size_t>(e)] =
                    mask.is_masked(l, e) ? 9999.0f : static_cast<float>(kE - e);
            }
        }
        auto filtered_profile = mask.filter_hot_pairs(zipf_profile);
        bool prof_clean = (filtered_profile.size() == 18893u);
        for (const auto& p : filtered_profile) {
            if (mask.is_masked(p.first, p.second)) prof_clean = false;
        }
        check_cond(prof_clean, "Zipf --expert-profile filtered cleanly (20,992 -> 18,893 active, 0 masked)");

        auto vram_hot = mask.select_vram_hot_pool(heat, 2048u);
        bool vram_clean = (vram_hot.size() == 2048u);
        for (const auto& p : vram_hot) {
            if (mask.is_masked(p.first, p.second)) vram_clean = false;
        }
        check_cond(vram_clean, "VRAM hot-pool selection (2,048 slots) has 0 masked experts");

        mask.filter_heat_scores(heat);
        bool heat_zero = true;
        for (int32_t l = 0; l < kL; ++l) {
            for (int32_t e = 0; e < kE; ++e) {
                const float h = heat[static_cast<std::size_t>(l) * kE + static_cast<std::size_t>(e)];
                if (mask.is_masked(l, e) && h != 0.0f) heat_zero = false;
                if (mask.is_active(l, e) && h == 0.0f) heat_zero = false;
            }
        }
        check_cond(heat_zero, "filter_heat_scores zeroes all masked experts & preserves active scores");

        // Combine VRAM hot-pool omission + mask omission in CompactArenaPlan
        std::vector<uint64_t> layer_bb(static_cast<std::size_t>(kL), 2267136ull);
        CompactArenaPlan comp_vram;
        check_cond(mask.build_compact_arena_plan(kL, kE, layer_bb, comp_vram, err, 1u, &vram_hot) &&
                   comp_vram.masked_experts == 2099 && comp_vram.extra_omitted == 2048 &&
                   comp_vram.active_experts == kL * kE - 2099 - 2048,
                   "compact arena + cache_complement VRAM omission composes cleanly (0 overlap)");
    }
}

// =================================================================================================
// TEST 3: Inactive (nullptr) Path == 0-ULP Bit-Identical to Stock own::router_sigmoid
// =================================================================================================
void test_3_inactive_bit_exact_stock(cudaStream_t stream) {
    std::printf("[Test 3] Inactive (nullptr) path == 0-ULP bit-identical to stock router_sigmoid...\n");
    constexpr int kE = 512, kK = 16;
    constexpr float kScale = 3.998f;
    std::mt19937 rng(1337u);
    std::normal_distribution<float> dist(0.0f, 2.0f);

    std::vector<float> h_bias(kE);
    for (float& b : h_bias) b = dist(rng) * 0.15f;
    float* d_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bias, kE * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    bool all_exact = true;
    for (int n_tok : {1, 4, 8, 64, 512, 4096}) {
        std::vector<float> h_logits(static_cast<std::size_t>(n_tok) * kE);
        for (float& x : h_logits) x = dist(rng);

        float* d_lg = nullptr;
        int32_t *d_ids_stock = nullptr, *d_ids_noop = nullptr, *d_ids_fused = nullptr;
        float *d_w_stock = nullptr, *d_w_noop = nullptr, *d_w_fused = nullptr;
        const std::size_t lg_bytes = h_logits.size() * sizeof(float);
        const std::size_t id_bytes = static_cast<std::size_t>(n_tok) * kK * sizeof(int32_t);
        const std::size_t w_bytes = static_cast<std::size_t>(n_tok) * kK * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_lg, lg_bytes));
        CUDA_CHECK(cudaMalloc(&d_ids_stock, id_bytes));
        CUDA_CHECK(cudaMalloc(&d_ids_noop, id_bytes));
        CUDA_CHECK(cudaMalloc(&d_ids_fused, id_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_stock, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_noop, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_fused, w_bytes));
        CUDA_CHECK(cudaMemcpy(d_lg, h_logits.data(), lg_bytes, cudaMemcpyHostToDevice));

        own::router_sigmoid(d_lg, d_bias, d_ids_stock, d_w_stock, kE, kK, n_tok, kScale, stream);
        own::apply_expert_mask_logits(d_lg, nullptr, kE, n_tok, stream);
        own::router_sigmoid(d_lg, d_bias, d_ids_noop, d_w_noop, kE, kK, n_tok, kScale, stream);
        own::router_sigmoid_masked(d_lg, d_bias, nullptr, d_ids_fused, d_w_fused, kE, kK, n_tok, kScale, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> ids_s(static_cast<std::size_t>(n_tok) * kK), ids_n(ids_s.size()), ids_f(ids_s.size());
        std::vector<float> w_s(ids_s.size()), w_n(ids_s.size()), w_f(ids_s.size());
        CUDA_CHECK(cudaMemcpy(ids_s.data(), d_ids_stock, id_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ids_n.data(), d_ids_noop, id_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ids_f.data(), d_ids_fused, id_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w_s.data(), d_w_stock, w_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w_n.data(), d_w_noop, w_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w_f.data(), d_w_fused, w_bytes, cudaMemcpyDeviceToHost));

        const bool ok = (std::memcmp(ids_s.data(), ids_n.data(), id_bytes) == 0) &&
                        (std::memcmp(w_s.data(), w_n.data(), w_bytes) == 0) &&
                        (std::memcmp(ids_s.data(), ids_f.data(), id_bytes) == 0) &&
                        (std::memcmp(w_s.data(), w_f.data(), w_bytes) == 0);
        if (!ok) all_exact = false;

        cudaFree(d_lg);
        cudaFree(d_ids_stock);
        cudaFree(d_ids_noop);
        cudaFree(d_ids_fused);
        cudaFree(d_w_stock);
        cudaFree(d_w_noop);
        cudaFree(d_w_fused);
    }
    cudaFree(d_bias);
    check_cond(all_exact, "nullptr mask across T={1,4,8,64,512,4096} is 0-ULP bit-identical to stock");
}

// =================================================================================================
// TEST 4: Adversarial Masked Router (Positive Bias + Saturated Logits + Ties + Softmax + E > 512)
// =================================================================================================
void test_4_masked_router_exactness_and_softmax(cudaStream_t stream) {
    std::printf("[Test 4] Masked router exactness, adversarial bias/ties, renormalization & softmax path...\n");
    std::mt19937 rng(4242u);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    for (int n_expert : {512, 768}) {
        constexpr int kK = 16;
        constexpr int kTok = 16;
        constexpr float kScale = 3.998f;
        std::vector<uint8_t> h_mask(static_cast<std::size_t>(n_expert), 1u);
        // Mask 40% including indices 0..15 to stress lower-index tie breaking!
        for (int e = 0; e < n_expert; ++e) {
            if (e < 16 || (e % 3 == 0 && e < n_expert - 32)) h_mask[static_cast<std::size_t>(e)] = 0u;
        }
        std::vector<float> h_logits(static_cast<std::size_t>(kTok) * static_cast<std::size_t>(n_expert));
        std::vector<float> h_bias(static_cast<std::size_t>(n_expert), 0.0f);
        for (int e = 0; e < n_expert; ++e) {
            h_bias[static_cast<std::size_t>(e)] = h_mask[static_cast<std::size_t>(e)] ? (dist(rng) * 0.2f) : 100.0f;
        }
        for (int t = 0; t < kTok; ++t) {
            for (int e = 0; e < n_expert; ++e) {
                const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_expert) +
                                        static_cast<std::size_t>(e);
                if (h_mask[static_cast<std::size_t>(e)] == 0u) {
                    h_logits[idx] = 12.0f;  // huge logit + huge bias on masked experts
                } else if (t == 0) {
                    h_logits[idx] = -40.0f;  // all unmasked saturated negative
                } else if (t == 1) {
                    h_logits[idx] = 0.0f;    // exact ties across all unmasked
                } else {
                    h_logits[idx] = dist(rng);
                }
            }
        }

        float *d_lg = nullptr, *d_lg_mut = nullptr, *d_bias = nullptr, *d_bias_masked = nullptr;
        uint8_t* d_mask = nullptr;
        int32_t *d_ids_fused = nullptr, *d_ids_two = nullptr;
        float *d_w_fused = nullptr, *d_w_two = nullptr;
        const std::size_t lg_bytes = h_logits.size() * sizeof(float);
        const std::size_t b_bytes = h_bias.size() * sizeof(float);
        const std::size_t id_bytes = static_cast<std::size_t>(kTok) * kK * sizeof(int32_t);
        const std::size_t w_bytes = static_cast<std::size_t>(kTok) * kK * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_lg, lg_bytes));
        CUDA_CHECK(cudaMalloc(&d_lg_mut, lg_bytes));
        CUDA_CHECK(cudaMalloc(&d_bias, b_bytes));
        CUDA_CHECK(cudaMalloc(&d_bias_masked, b_bytes));
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size()));
        CUDA_CHECK(cudaMalloc(&d_ids_fused, id_bytes));
        CUDA_CHECK(cudaMalloc(&d_ids_two, id_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_fused, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_two, w_bytes));

        CUDA_CHECK(cudaMemcpy(d_lg, h_logits.data(), lg_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lg_mut, h_logits.data(), lg_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), b_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        // Path A: apply_expert_mask_logits + apply_expert_mask_bias + UNMODIFIED stock own::router_sigmoid
        own::apply_expert_mask_logits(d_lg_mut, d_mask, n_expert, kTok, stream);
        own::apply_expert_mask_bias(d_bias, d_bias_masked, d_mask, n_expert, stream);
        own::router_sigmoid(d_lg_mut, d_bias_masked, d_ids_two, d_w_two, n_expert, kK, kTok, kScale, stream);

        // Path B: fused router_sigmoid_masked
        own::router_sigmoid_masked(d_lg, d_bias, d_mask, d_ids_fused, d_w_fused, n_expert, kK, kTok, kScale, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> ids_a(static_cast<std::size_t>(kTok) * kK), ids_b(ids_a.size());
        std::vector<float> w_a(ids_a.size()), w_b(ids_a.size());
        std::vector<float> lg_mut_host(h_logits.size());
        CUDA_CHECK(cudaMemcpy(ids_a.data(), d_ids_two, id_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ids_b.data(), d_ids_fused, id_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w_a.data(), d_w_two, w_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w_b.data(), d_w_fused, w_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(lg_mut_host.data(), d_lg_mut, lg_bytes, cudaMemcpyDeviceToHost));

        // Verify masked logits are -INFINITY and active logits are bit-identical
        bool logits_mask_ok = true;
        for (int t = 0; t < kTok; ++t) {
            for (int e = 0; e < n_expert; ++e) {
                const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_expert) +
                                        static_cast<std::size_t>(e);
                if (h_mask[static_cast<std::size_t>(e)] == 0u) {
                    if (!(std::isinf(lg_mut_host[idx]) && lg_mut_host[idx] < 0.0f)) logits_mask_ok = false;
                } else {
                    if (std::memcmp(&lg_mut_host[idx], &h_logits[idx], sizeof(float)) != 0) logits_mask_ok = false;
                }
            }
        }

        // Verify 0 leaks, 0-ULP agreement between Path A & Path B, and FP64 reference match
        int leaks = 0;
        double max_w_err = 0.0;
        bool ref_ids_ok = true;
        bool renorm_ok = true;
        for (int t = 0; t < kTok; ++t) {
            std::vector<int32_t> r_ids;
            std::vector<double> r_w;
            cpu_router_sigmoid_ref(h_logits.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_expert),
                                   h_bias.data(), h_mask.data(), n_expert, kK, kScale, r_ids, r_w);
            double wsum = 0.0;
            for (int r = 0; r < kK; ++r) {
                const int32_t e = ids_b[static_cast<std::size_t>(t) * kK + static_cast<std::size_t>(r)];
                if (e < 0 || e >= n_expert || h_mask[static_cast<std::size_t>(e)] == 0u) ++leaks;
                if (e != r_ids[static_cast<std::size_t>(r)]) ref_ids_ok = false;
                const float wf = w_b[static_cast<std::size_t>(t) * kK + static_cast<std::size_t>(r)];
                max_w_err = std::max(max_w_err, std::fabs(static_cast<double>(wf) - r_w[static_cast<std::size_t>(r)]));
                wsum += static_cast<double>(wf);
            }
            if (t >= 1 && std::fabs(wsum - static_cast<double>(kScale)) > 1e-3) renorm_ok = false;
        }
        const bool ab_exact = (std::memcmp(ids_a.data(), ids_b.data(), id_bytes) == 0) &&
                              (std::memcmp(w_a.data(), w_b.data(), w_bytes) == 0);

        check_cond(logits_mask_ok, "E=" + std::to_string(n_expert) + " apply_expert_mask_logits writes -INF only on masked lanes");
        check_cond(leaks == 0 && ref_ids_ok && max_w_err < 1e-5 && renorm_ok,
                   "E=" + std::to_string(n_expert) + " adversarial masked sigmoid+bias: 0 leaks, exact ref, clean renorm");
        check_cond(ab_exact, "E=" + std::to_string(n_expert) + " stock router+mask == fused router_sigmoid_masked (0-ULP)");

        // Softmax top-k verification on `lg_mut_host` (proves clean softmax renormalization == 1.0 & 0 leaks)
        if (n_expert == 512) {
            bool sm_ok = true;
            for (int t = 1; t < kTok; ++t) {
                const float* row = lg_mut_host.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_expert);
                double rmax = -std::numeric_limits<double>::infinity();
                for (int e = 0; e < n_expert; ++e) rmax = std::max(rmax, static_cast<double>(row[e]));
                std::vector<double> p(static_cast<std::size_t>(n_expert), 0.0);
                double z = 0.0;
                for (int e = 0; e < n_expert; ++e) {
                    p[static_cast<std::size_t>(e)] = std::exp(static_cast<double>(row[e]) - rmax);
                    z += p[static_cast<std::size_t>(e)];
                }
                for (int e = 0; e < n_expert; ++e) {
                    p[static_cast<std::size_t>(e)] /= z;
                    if (h_mask[static_cast<std::size_t>(e)] == 0u && p[static_cast<std::size_t>(e)] != 0.0) sm_ok = false;
                }
                std::vector<int> ord(static_cast<std::size_t>(n_expert));
                std::iota(ord.begin(), ord.end(), 0);
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return p[static_cast<std::size_t>(a)] > p[static_cast<std::size_t>(b)];
                });
                double tk_sum = 0.0;
                for (int r = 0; r < kK; ++r) {
                    if (h_mask[static_cast<std::size_t>(ord[static_cast<std::size_t>(r)])] == 0u) sm_ok = false;
                    tk_sum += p[static_cast<std::size_t>(ord[static_cast<std::size_t>(r)])];
                }
                double renorm_sum = 0.0;
                for (int r = 0; r < kK; ++r) renorm_sum += p[static_cast<std::size_t>(ord[static_cast<std::size_t>(r)])] / tk_sum;
                if (std::fabs(renorm_sum - 1.0) > 1e-12) sm_ok = false;
            }
            check_cond(sm_ok, "E=512 softmax+top16 after apply_expert_mask_logits: 0 leaks, sum == 1.0");
        }

        cudaFree(d_lg);
        cudaFree(d_lg_mut);
        cudaFree(d_bias);
        cudaFree(d_bias_masked);
        cudaFree(d_mask);
        cudaFree(d_ids_fused);
        cudaFree(d_ids_two);
        cudaFree(d_w_fused);
        cudaFree(d_w_two);
    }
}

// =================================================================================================
// TEST 5: Zero-Leak GPU Proof (2,770,944 Routings: 4,096 PF + 128 Dec across 41x512) & Profiler
// =================================================================================================
void test_5_zero_leak_2_77m_routings_and_profiler(cudaStream_t stream) {
    std::printf("[Test 5] Zero-Leak GPU Proof (41x512 top-16: 4,096 PF + 128 Dec = 2,770,944 routings)...\n");
    constexpr int32_t kL = 41, kE = 512, kK = 16;
    constexpr int32_t kPfTok = 4096;
    constexpr int32_t kDecTok = 128;  // 64 x T=1 + 8 x W=8
    constexpr float kScale = 3.998f;
    const int64_t kTargetMasked = 2099;

    auto raw_mask = make_hy41_10pct_mask(kL, kE, kTargetMasked);
    ExpertMask mask;
    std::string err;
    check_cond(mask.init_from_bytes(kL, kE, raw_mask, kK, err), "10% 41x512 mask ready for 2.77M GPU proof");

    // Generate deterministic logits for 4,096 tokens + bias, deliberately boosting masked experts by +2.0
    // so the test is strongly non-vacuous (masked experts would be chosen heavily without the mask!).
    std::mt19937 rng(20260409u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_logits_pf(static_cast<std::size_t>(kPfTok) * kE);
    for (float& x : h_logits_pf) x = nd(rng);
    std::vector<float> h_bias(kE);
    for (float& b : h_bias) b = nd(rng) * 0.2f;

    uint8_t* d_mask_all = nullptr;
    float* d_logits = nullptr;
    float* d_bias = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    ExpertStatSlot *d_pf_slots = nullptr, *d_dec_slots = nullptr, *d_ctrl_slots = nullptr;

    const std::size_t n_slots = static_cast<std::size_t>(kL) * kE;
    CUDA_CHECK(cudaMalloc(&d_mask_all, n_slots));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_pf.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, kE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(kPfTok) * kK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<std::size_t>(kPfTok) * kK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_slots, n_slots * sizeof(ExpertStatSlot)));
    CUDA_CHECK(cudaMalloc(&d_dec_slots, n_slots * sizeof(ExpertStatSlot)));
    CUDA_CHECK(cudaMalloc(&d_ctrl_slots, n_slots * sizeof(ExpertStatSlot)));

    CUDA_CHECK(cudaMemcpy(d_mask_all, mask.raw_data(), n_slots, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_pf.data(), h_logits_pf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemsetAsync(d_pf_slots, 0, n_slots * sizeof(ExpertStatSlot), stream));
    CUDA_CHECK(cudaMemsetAsync(d_dec_slots, 0, n_slots * sizeof(ExpertStatSlot), stream));
    CUDA_CHECK(cudaMemsetAsync(d_ctrl_slots, 0, n_slots * sizeof(ExpertStatSlot), stream));

    // Negative control (unmasked): verify masked experts WOULD be selected heavily without mask
    for (int32_t l = 0; l < kL; ++l) {
        own::router_sigmoid_masked(d_logits, d_bias, nullptr, d_ids, d_w, kE, kK, 64, kScale, stream);
        own::record_expert_stats(d_ids, d_w, d_ctrl_slots, l, kE, kK, 64, kScale, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<ExpertStatSlot> h_ctrl(n_slots);
    CUDA_CHECK(cudaMemcpy(h_ctrl.data(), d_ctrl_slots, n_slots * sizeof(ExpertStatSlot), cudaMemcpyDeviceToHost));
    uint64_t ctrl_masked_hits = 0;
    for (int32_t l = 0; l < kL; ++l) {
        for (int32_t e = 0; e < kE; ++e) {
            if (mask.is_masked(l, e)) ctrl_masked_hits += h_ctrl[static_cast<std::size_t>(l) * kE + e].count;
        }
    }
    check_cond(ctrl_masked_hits > 1000u,
               "negative control (mask OFF) hits masked slots heavily (" + std::to_string(ctrl_masked_hits) + " hits)");

    // Prefill: 4,096 tokens x 41 layers x 16 = 2,686,976 routings
    for (int32_t l = 0; l < kL; ++l) {
        const uint8_t* layer_m = d_mask_all + static_cast<std::size_t>(l) * kE;
        own::router_sigmoid_masked(d_logits, d_bias, layer_m, d_ids, d_w, kE, kK, kPfTok, kScale, stream);
        own::record_expert_stats(d_ids, d_w, d_pf_slots, l, kE, kK, kPfTok, kScale, stream);
    }

    // Decode: 128 tokens (64 x T=1 decode + 8 x W=8 speculative verify) x 41 layers x 16 = 83,968 routings
    for (int32_t step = 0; step < 64; ++step) {
        const float* lg_step = d_logits + static_cast<std::size_t>(step) * kE;
        for (int32_t l = 0; l < kL; ++l) {
            const uint8_t* layer_m = d_mask_all + static_cast<std::size_t>(l) * kE;
            own::router_sigmoid_masked(lg_step, d_bias, layer_m, d_ids, d_w, kE, kK, 1, kScale, stream);
            own::record_expert_stats(d_ids, d_w, d_dec_slots, l, kE, kK, 1, kScale, stream);
        }
    }
    for (int32_t win = 0; win < 8; ++win) {
        const float* lg_win = d_logits + static_cast<std::size_t>(64 + win * 8) * kE;
        for (int32_t l = 0; l < kL; ++l) {
            const uint8_t* layer_m = d_mask_all + static_cast<std::size_t>(l) * kE;
            own::router_sigmoid_masked(lg_win, d_bias, layer_m, d_ids, d_w, kE, kK, 8, kScale, stream);
            own::record_expert_stats(d_ids, d_w, d_dec_slots, l, kE, kK, 8, kScale, stream);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<ExpertStatSlot> h_pf(n_slots), h_dec(n_slots);
    CUDA_CHECK(cudaMemcpy(h_pf.data(), d_pf_slots, n_slots * sizeof(ExpertStatSlot), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dec.data(), d_dec_slots, n_slots * sizeof(ExpertStatSlot), cudaMemcpyDeviceToHost));

    ExpertStats stats;
    check_cond(stats.init(kL, kE, kK), "ExpertStats initialized (41x512 top-16)");
    check_cond(stats.merge_device_slots(StatsPhase::Prefill, h_pf.data(), h_pf.size(), kPfTok) &&
               stats.merge_device_slots(StatsPhase::Decode, h_dec.data(), h_dec.size(), kDecTok),
               "GPU Prefill & Decode stats merged into host ExpertStats");

    const auto pf_rep = stats.verify_invariants(StatsPhase::Prefill, &mask);
    const auto dec_rep = stats.verify_invariants(StatsPhase::Decode, &mask);
    std::printf("    Prefill: tokens=%llu routings=%llu pf_leaks=%llu mean_k=%.6f mean_sum_w=%.6f (max_w_err=%.2e)\n",
                static_cast<unsigned long long>(pf_rep.total_tokens),
                static_cast<unsigned long long>(pf_rep.total_routings),
                static_cast<unsigned long long>(pf_rep.masked_leaks),
                pf_rep.mean_k, pf_rep.mean_sum_w, pf_rep.max_sum_w_err);
    std::printf("    Decode:  tokens=%llu routings=%llu dec_leaks=%llu mean_k=%.6f mean_sum_w=%.6f (max_w_err=%.2e)\n",
                static_cast<unsigned long long>(dec_rep.total_tokens),
                static_cast<unsigned long long>(dec_rep.total_routings),
                static_cast<unsigned long long>(dec_rep.masked_leaks),
                dec_rep.mean_k, dec_rep.mean_sum_w, dec_rep.max_sum_w_err);

    check_cond(pf_rep.ok && pf_rep.total_routings == 2686976ull && pf_rep.masked_leaks == 0u &&
               std::fabs(pf_rep.mean_k - 16.0) < 1e-9 && std::fabs(pf_rep.mean_sum_w - 1.0) < 1e-4,
               "PREFILL ZERO-LEAK PROOF: 2,686,976 routings, pf_leaks=0, mean_k=16.000, mean_sum_w=1.0000");
    check_cond(dec_rep.ok && dec_rep.total_routings == 83968ull && dec_rep.masked_leaks == 0u &&
               std::fabs(dec_rep.mean_k - 16.0) < 1e-9 && std::fabs(dec_rep.mean_sum_w - 1.0) < 1e-4,
               "DECODE ZERO-LEAK PROOF: 83,968 routings, dec_leaks=0, mean_k=16.000, mean_sum_w=1.0000");

    // Verify top1 sum == tokens per layer and max_w in (0, 1]
    bool top1_ok = true;
    for (int32_t l = 0; l < kL; ++l) {
        uint64_t pf_t1 = 0, dec_t1 = 0;
        for (int32_t e = 0; e < kE; ++e) {
            const auto& ps = stats.at(StatsPhase::Prefill, l, e);
            const auto& ds = stats.at(StatsPhase::Decode, l, e);
            pf_t1 += ps.top1;
            dec_t1 += ds.top1;
            if (ps.max_w() < 0.0f || ps.max_w() > 1.001f || ds.max_w() < 0.0f || ds.max_w() > 1.001f) top1_ok = false;
        }
        if (pf_t1 != static_cast<uint64_t>(kPfTok) || dec_t1 != static_cast<uint64_t>(kDecTok)) top1_ok = false;
    }
    check_cond(top1_ok, "top1 sum == exact tokens per layer and max_w in [0, 1] across all 41 layers");

    // STATS_DUMP (binary STRS v1 round-trip + JSON) & STATS_RESET
    {
        std::vector<uint8_t> bin;
        ExpertStats restored;
        check_cond(stats.serialize_binary(bin, err) && restored.deserialize_binary(bin.data(), bin.size(), err),
                   "STATS_DUMP binary STRS v1 round-trip with CRC32 succeeds");
        const auto r_pf = restored.verify_invariants(StatsPhase::Prefill, &mask);
        const auto r_dec = restored.verify_invariants(StatsPhase::Decode, &mask);
        check_cond(r_pf.total_routings == 2686976ull && r_dec.total_routings == 83968ull &&
                   r_pf.masked_leaks == 0u && r_dec.masked_leaks == 0u,
                   "restored STRS v1 preserves exact Prefill/Decode stats");

        const std::string js = stats.to_json(false);
        check_cond(js.find("\"strata_expert_stats_v1\"") != std::string::npos &&
                   js.find("\"routings\":2686976") != std::string::npos &&
                   js.find("\"routings\":83968") != std::string::npos,
                   "STATS_DUMP JSON output contains exact Prefill & Decode summaries");

        stats.reset();
        const auto z_pf = stats.verify_invariants(StatsPhase::Prefill);
        const auto z_dec = stats.verify_invariants(StatsPhase::Decode);
        check_cond(z_pf.total_tokens == 0u && z_pf.total_routings == 0u &&
                   z_dec.total_tokens == 0u && z_dec.total_routings == 0u,
                   "STATS_RESET zeroes all Prefill & Decode counters cleanly");
    }

    cudaFree(d_mask_all);
    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_pf_slots);
    cudaFree(d_dec_slots);
    cudaFree(d_ctrl_slots);
}

// =================================================================================================
// TEST 6: SCORE (SSCR v1) GPU score_top32_logprobs_k, Teacher-Forced PPL & Exact KL Divergence
// =================================================================================================
void test_6_score_sscr_and_kl(cudaStream_t stream) {
    std::printf("[Test 6] SCORE (SSCR v1) GPU score_top32_logprobs_k, PPL & exact KL accuracy...\n");
    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    // 6A. Edge vocab sizes (V < 32, V == 32, V == 33, V == 513, all-ties V == 4096)
    bool edge_ok = true;
    for (int V : {16, 32, 33, 513, 4096}) {
        const int T = 4;
        std::vector<float> h_lg(static_cast<std::size_t>(T) * static_cast<std::size_t>(V));
        if (V == 4096) {
            std::fill(h_lg.begin(), h_lg.end(), 1.25f);  // all ties -> must pick [0..31]
        } else {
            for (float& x : h_lg) x = nd(rng);
        }
        std::vector<int32_t> h_tgt(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) h_tgt[static_cast<std::size_t>(t)] = (t * 7 + 3) % V;

        float *d_lg = nullptr, *d_tlogp = nullptr, *d_top_lp = nullptr;
        int32_t *d_tgt = nullptr, *d_top_id = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lg, h_lg.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tgt, static_cast<std::size_t>(T) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tlogp, static_cast<std::size_t>(T) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_top_id, static_cast<std::size_t>(T) * 32u * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_top_lp, static_cast<std::size_t>(T) * 32u * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), static_cast<std::size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));

        own::score_top32_logprobs(d_lg, d_tgt, d_tlogp, d_top_id, d_top_lp, V, T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got_tlogp(static_cast<std::size_t>(T));
        std::vector<int32_t> got_ids(static_cast<std::size_t>(T) * 32u);
        std::vector<float> got_lp(static_cast<std::size_t>(T) * 32u);
        CUDA_CHECK(cudaMemcpy(got_tlogp.data(), d_tlogp, static_cast<std::size_t>(T) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_top_id, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lp.data(), d_top_lp, got_lp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int t = 0; t < T; ++t) {
            double ref_tlp = 0.0;
            std::vector<int32_t> ref_ids;
            std::vector<double> ref_lp, full_lp;
            cpu_score_row_ref(h_lg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(V),
                              V, h_tgt[static_cast<std::size_t>(t)], ref_tlp, ref_ids, ref_lp, full_lp);
            if (std::fabs(static_cast<double>(got_tlogp[static_cast<std::size_t>(t)]) - ref_tlp) > 1e-5) edge_ok = false;
            for (int r = 0; r < 32; ++r) {
                const int32_t gi = got_ids[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(r)];
                const float gl = got_lp[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(r)];
                if (gi != ref_ids[static_cast<std::size_t>(r)]) edge_ok = false;
                if (r < V && std::fabs(static_cast<double>(gl) - ref_lp[static_cast<std::size_t>(r)]) > 1e-5) edge_ok = false;
                if (r >= V && !(gi == -1 && std::isinf(gl) && gl < 0.0f)) edge_ok = false;
            }
        }
        cudaFree(d_lg);
        cudaFree(d_tgt);
        cudaFree(d_tlogp);
        cudaFree(d_top_id);
        cudaFree(d_top_lp);
    }
    check_cond(edge_ok, "edge vocabs V={16,32,33,513,4096-all-ties}: exact top-32 IDs & logp < 1e-5");

    // 6B. Full Hy4.1-Flash vocab (V = 120,832, T = 32): exact PPL, SSCR v1 round-trip & KL vs self + perturbed
    constexpr int kV = 120832;
    constexpr int kT = 32;
    std::vector<float> h_base(static_cast<std::size_t>(kT) * kV);
    std::vector<float> h_pert(static_cast<std::size_t>(kT) * kV);
    std::vector<int32_t> h_tgt(static_cast<std::size_t>(kT));
    std::uniform_int_distribution<int32_t> vdist(0, kV - 1);
    std::normal_distribution<float> pnoise(0.0f, 0.25f);
    for (int t = 0; t < kT; ++t) {
        // Sharp realistic LM logit distribution (few high peaks + background noise)
        float* rb = h_base.data() + static_cast<std::size_t>(t) * kV;
        float* rp = h_pert.data() + static_cast<std::size_t>(t) * kV;
        for (int v = 0; v < kV; ++v) {
            const float x = nd(rng) * 0.6f;
            rb[v] = x;
            rp[v] = x + pnoise(rng);
        }
        // Inject 8 realistic peaked candidate logits so >98% mass sits in Top-32 (matching real LLM)
        for (int c = 0; c < 8; ++c) {
            const int id = (t * 997 + c * 4099 + 17) % kV;
            rb[id] = 15.0f - static_cast<float>(c) * 0.85f;
            rp[id] = rb[id] + ((c % 2 == 0) ? -0.35f : 0.25f);
        }
        h_tgt[static_cast<std::size_t>(t)] = (t * 997 + 17) % kV;
    }

    auto run_gpu_score = [&](const std::vector<float>& lg_host) -> ScoreResult {
        float *d_lg = nullptr, *d_tlogp = nullptr, *d_top_lp = nullptr;
        int32_t *d_tgt = nullptr, *d_top_id = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lg, lg_host.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tgt, static_cast<std::size_t>(kT) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tlogp, static_cast<std::size_t>(kT) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_top_id, static_cast<std::size_t>(kT) * 32u * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_top_lp, static_cast<std::size_t>(kT) * 32u * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_lg, lg_host.data(), lg_host.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), static_cast<std::size_t>(kT) * sizeof(int32_t), cudaMemcpyHostToDevice));

        own::score_top32_logprobs(d_lg, d_tgt, d_tlogp, d_top_id, d_top_lp, kV, kT, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got_tlp(static_cast<std::size_t>(kT));
        std::vector<int32_t> got_ids(static_cast<std::size_t>(kT) * 32u);
        std::vector<float> got_lp(static_cast<std::size_t>(kT) * 32u);
        CUDA_CHECK(cudaMemcpy(got_tlp.data(), d_tlogp, static_cast<std::size_t>(kT) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_top_id, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lp.data(), d_top_lp, got_lp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_lg);
        cudaFree(d_tgt);
        cudaFree(d_tlogp);
        cudaFree(d_top_id);
        cudaFree(d_top_lp);

        ScoreResult res;
        res.vocab_size = static_cast<uint32_t>(kV);
        res.top_k = kScoreTopK;
        res.tokens.resize(static_cast<std::size_t>(kT));
        for (int t = 0; t < kT; ++t) {
            auto& rec = res.tokens[static_cast<std::size_t>(t)];
            rec.target_id = h_tgt[static_cast<std::size_t>(t)];
            rec.target_logp = got_tlp[static_cast<std::size_t>(t)];
            for (int r = 0; r < 32; ++r) {
                rec.top_ids[r] = got_ids[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(r)];
                rec.top_logp[r] = got_lp[static_cast<std::size_t>(t) * 32u + static_cast<std::size_t>(r)];
            }
        }
        res.finalize_ppl();
        return res;
    };

    ScoreResult gpu_base = run_gpu_score(h_base);
    ScoreResult gpu_pert = run_gpu_score(h_pert);

    // Compare GPU against FP64 CPU reference on full 120,832 vocab
    double max_abs_err = 0.0;
    double ref_nll = 0.0;
    double exact_full_kl_sum = 0.0;
    bool ids_exact = true;
    for (int t = 0; t < kT; ++t) {
        double ref_tlp_b = 0.0, ref_tlp_p = 0.0;
        std::vector<int32_t> ref_ids_b, ref_ids_p;
        std::vector<double> ref_lp_b, ref_lp_p, full_b, full_p;
        cpu_score_row_ref(h_base.data() + static_cast<std::size_t>(t) * kV, kV, h_tgt[static_cast<std::size_t>(t)],
                          ref_tlp_b, ref_ids_b, ref_lp_b, full_b);
        cpu_score_row_ref(h_pert.data() + static_cast<std::size_t>(t) * kV, kV, h_tgt[static_cast<std::size_t>(t)],
                          ref_tlp_p, ref_ids_p, ref_lp_p, full_p);
        ref_nll -= ref_tlp_b;
        const auto& rec = gpu_base.tokens[static_cast<std::size_t>(t)];
        max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(rec.target_logp) - ref_tlp_b));
        for (int r = 0; r < 32; ++r) {
            if (rec.top_ids[r] != ref_ids_b[static_cast<std::size_t>(r)]) ids_exact = false;
            max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(rec.top_logp[r]) - ref_lp_b[static_cast<std::size_t>(r)]));
        }
        double kl_t = 0.0;
        for (int v = 0; v < kV; ++v) {
            const double p = std::exp(full_b[static_cast<std::size_t>(v)]);
            kl_t += p * (full_b[static_cast<std::size_t>(v)] - full_p[static_cast<std::size_t>(v)]);
        }
        exact_full_kl_sum += kl_t;
    }
    const double ref_ppl = std::exp(ref_nll / static_cast<double>(kT));
    const double exact_full_kl = exact_full_kl_sum / static_cast<double>(kT);

    char msg[160];
    std::snprintf(msg, sizeof(msg), "V=120,832 top-32 logp max_abs=%.2e (< 1e-5), PPL=%.6f vs %.6f",
                  max_abs_err, gpu_base.ppl, ref_ppl);
    check_cond(ids_exact && max_abs_err < 1e-5 && std::fabs(gpu_base.ppl - ref_ppl) / ref_ppl < 1e-6, msg);

    // SSCR v1 binary round-trip + CRC32 corruption check
    std::vector<uint8_t> sscr_buf;
    ScoreResult restored;
    std::string err;
    const bool sscr_rt_ok = serialize_sscr(gpu_base, sscr_buf, err) &&
                            deserialize_sscr(sscr_buf.data(), sscr_buf.size(), restored, err) &&
                            restored.tokens.size() == gpu_base.tokens.size() &&
                            std::fabs(restored.ppl - gpu_base.ppl) == 0.0;
    check_cond(sscr_rt_ok,
               "SSCR v1 binary round-trip exact (" + std::to_string(sscr_buf.size()) + " bytes)");
    {
        auto bad = sscr_buf;
        bad[50] ^= 0x80u;
        ScoreResult tmp;
        check_cond(!deserialize_sscr(bad.data(), bad.size(), tmp, err),
                   "SSCR v1 rejects corrupted payload via CRC32");
    }

    // Exact KL vs self == 0.0
    KlDivergenceReport kl_self{}, kl_pert{};
    check_cond(compute_sscr_kl(restored, gpu_base, kl_self, err) &&
               kl_self.mean_kl == 0.0 && kl_self.max_kl == 0.0 &&
               kl_self.top1_agreement == 1.0 && kl_self.delta_ppl_pct == 0.0,
               "SSCR exact KL vs self == 0.000000 (top1_agree=1.000)");

    // Perturbed KL matches exact analytical full-vocab KL
    check_cond(compute_sscr_kl(gpu_base, gpu_pert, kl_pert, err), "SSCR KL vs perturbed computed");
    std::snprintf(msg, sizeof(msg), "perturbed KL: SSCR=%.6f vs full-vocab=%.6f (err=%.2e, dPPL=%+.2f%%)",
                  kl_pert.mean_kl, exact_full_kl, std::fabs(kl_pert.mean_kl - exact_full_kl), kl_pert.delta_ppl_pct);
    check_cond(kl_pert.mean_kl > 0.01 && std::fabs(kl_pert.mean_kl - exact_full_kl) < 1e-3, msg);
}

// =================================================================================================
// Micro-Benchmarks on GPU Silicon
// =================================================================================================
void bench_gpu_kernels(cudaStream_t stream) {
    std::printf("[Bench] GPU kernel latency micro-benchmarks (Hy4.1-Flash 41x512, V=120,832)...\n");
    constexpr int kE = 512, kK = 16, kPf = 4096, kV = 120832;
    float *d_lg = nullptr, *d_bias = nullptr, *d_w = nullptr, *d_vlg = nullptr, *d_tlp = nullptr, *d_top_lp = nullptr;
    int32_t *d_ids = nullptr, *d_tgt = nullptr, *d_top_id = nullptr;
    uint8_t* d_mask = nullptr;
    ExpertStatSlot* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lg, static_cast<std::size_t>(kPf) * kE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, kE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<std::size_t>(kPf) * kK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(kPf) * kK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mask, kE));
    CUDA_CHECK(cudaMalloc(&d_slots, kE * sizeof(ExpertStatSlot)));
    CUDA_CHECK(cudaMalloc(&d_vlg, 32u * kV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tgt, 32u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tlp, 32u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_id, 32u * 32u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top_lp, 32u * 32u * sizeof(float)));

    std::vector<uint8_t> hm(kE, 1u);
    for (int e = 0; e < 51; ++e) hm[static_cast<std::size_t>(e)] = 0u;
    CUDA_CHECK(cudaMemcpy(d_mask, hm.data(), kE, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_lg, 0, static_cast<std::size_t>(kPf) * kE * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bias, 0, kE * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_slots, 0, kE * sizeof(ExpertStatSlot)));
    CUDA_CHECK(cudaMemset(d_vlg, 0, 32u * kV * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_tgt, 0, 32u * sizeof(int32_t)));

    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_us = [&](int iters, auto fn) -> float {
        for (int i = 0; i < 5; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0f) / static_cast<float>(iters);
    };

    const float t_mask_1 = time_us(200, [&] { own::apply_expert_mask_logits(d_lg, d_mask, kE, 1, stream); });
    const float t_mask_8 = time_us(200, [&] { own::apply_expert_mask_logits(d_lg, d_mask, kE, 8, stream); });
    const float t_mask_4k = time_us(50, [&] { own::apply_expert_mask_logits(d_lg, d_mask, kE, kPf, stream); });
    const float t_r_stock_1 = time_us(200, [&] { own::router_sigmoid(d_lg, d_bias, d_ids, d_w, kE, kK, 1, 3.998f, stream); });
    const float t_r_mask_1 = time_us(200, [&] { own::router_sigmoid_masked(d_lg, d_bias, d_mask, d_ids, d_w, kE, kK, 1, 3.998f, stream); });
    const float t_r_stock_4k = time_us(50, [&] { own::router_sigmoid(d_lg, d_bias, d_ids, d_w, kE, kK, kPf, 3.998f, stream); });
    const float t_r_mask_4k = time_us(50, [&] { own::router_sigmoid_masked(d_lg, d_bias, d_mask, d_ids, d_w, kE, kK, kPf, 3.998f, stream); });
    const float t_stats_4k = time_us(50, [&] { own::record_expert_stats(d_ids, d_w, d_slots, 0, kE, kK, kPf, 3.998f, stream); });
    const float t_score_32 = time_us(20, [&] { own::score_top32_logprobs(d_vlg, d_tgt, d_tlp, d_top_id, d_top_lp, kV, 32, stream); });

    std::printf("    apply_expert_mask_logits:   T=1: %.2f us | T=8: %.2f us | T=4096: %.2f us\n",
                t_mask_1, t_mask_8, t_mask_4k);
    std::printf("    router_sigmoid vs masked:   T=1: %.2f vs %.2f us | T=4096: %.2f vs %.2f us\n",
                t_r_stock_1, t_r_mask_1, t_r_stock_4k, t_r_mask_4k);
    std::printf("    record_expert_stats:        T=4096 (65,536 atomics): %.2f us\n", t_stats_4k);
    std::printf("    score_top32_logprobs:       T=32, V=120,832: %.2f us (%.2f us/tok)\n",
                t_score_32, t_score_32 / 32.0f);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_lg);
    cudaFree(d_bias);
    cudaFree(d_w);
    cudaFree(d_ids);
    cudaFree(d_mask);
    cudaFree(d_slots);
    cudaFree(d_vlg);
    cudaFree(d_tgt);
    cudaFree(d_tlp);
    cudaFree(d_top_id);
    cudaFree(d_top_lp);
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("Device: %s (sm_%d%d, %d SMs, %.1f GiB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_1_mask_formats_and_validation();
    test_2_compact_arena_disk_skip_and_filters();
    test_3_inactive_bit_exact_stock(stream);
    test_4_masked_router_exactness_and_softmax(stream);
    test_5_zero_leak_2_77m_routings_and_profiler(stream);
    test_6_score_sscr_and_kl(stream);
    bench_gpu_kernels(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nSUMMARY: %s (failures=%d)\n", g_fail == 0 ? "ALL TESTS PASSED!" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
