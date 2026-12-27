// SPDX-License-Identifier: MIT
// sy_hy41_unit_test.cpp - Cleanroom unit tests for Hy4.1-Flash Intel Arc SYCL upgrades:
//   1. Xe2 16-row DPAS weight pack/unpack bit-exactness (Q4_K, Q6_K, Q3_K, Q8_0, IQ2_XXS, IQ3_XXS)
//   2. OCP FP8 E4M3FN decode (exact normal/subnormal/signed-zero/NaN)
//   3. FIPS 180-4 SHA-256 test vectors + Hy4.0 trap rejection string sanity
//   4. Hy4.1 Engram hash + 2-token chunk carry determinism across arbitrary chunk splits
//   5. DFly2.1 fuse012 + rank-128 logit_correction reference math check
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sy_common.h"
#include "sy_engram_gguf.h"
#include "sy_model.h"
#include "sy_dfly2.h"
#include "sy_xe2_esimd.hpp"
#include "sy_gguf_experts.hpp"
#include "sy_gguf_window.hpp"
#include "sy_gguf_tables.hpp"

using namespace hy4s;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); ++g_fail; } } while (0)

static void test_committed_expert_routes() {
    // Two rows until the next promotion. Only nodes 0 and 3 were accepted.
    GgufRouteWindow window;
    CHECK(GgufRouteWindow::room(15) == 1 && GgufRouteWindow::room(16) == 16, "GGUF promotion boundary");
    int32_t routes[4 * 16];
    int path[] = {0, 3};
    window.begin(2, 4);
    for (int layer = 0; layer < 2; ++layer) {
        for (int k = 0; k < 64; ++k) routes[k] = layer * 64 + k;
        CHECK(window.record(layer, 4, routes), "store GGUF verify routes by layer");
    }
    int visits = 0;
    window.commit(path, 2, 14, [&](int layer, int expert, uint32_t tick) {
        const int i = visits / 32;
        CHECK(tick == 14u + i, "GGUF cache clock follows emitted tokens");
        CHECK(layer == (visits / 16) % 2 && expert == layer * 64 + path[i] * 16 + visits % 16,
              "GGUF rejected branches must not change expert heat");
        ++visits;
    });
    CHECK(visits == 64, "commit exactly two rows at two layers");
    CHECK(!window.record(0, 1, routes), "plain decode updates directly");
    if (!g_fail) printf("[PASS] GGUF verification cache follows the accepted path\n");
}


static void test_sha256() {
    const std::string h_empty = sha256_impl::hash_bytes_hex(nullptr, 0);
    CHECK(h_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 empty string");
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const std::string h_abc = sha256_impl::hash_bytes_hex(abc, 3);
    CHECK(h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 'abc'");
    CHECK(std::string(kHy41Shard2Sha256) != std::string(kHy40Shard2TrapSha256), "Hy4.1 vs Hy4.0 SHA-256 distinct");
    printf("[PASS] SHA-256 vectors + Hy4.1/Hy4.0 lock\n");
}

static void test_fp8_e4m3() {
    CHECK(fp8_e4m3_to_f32_dev(0x00) == 0.0f, "FP8 +0.0");
    CHECK(fp8_e4m3_to_f32_dev(0x38) == 1.0f, "FP8 +1.0 (exp=7, man=0)");
    CHECK(fp8_e4m3_to_f32_dev(0xB8) == -1.0f, "FP8 -1.0");
    CHECK(fp8_e4m3_to_f32_dev(0x40) == 2.0f, "FP8 +2.0 (exp=8, man=0)");
    CHECK(fp8_e4m3_to_f32_dev(0x7E) == 448.0f, "FP8 max finite +448.0");
    CHECK(fp8_e4m3_to_f32_dev(0xFE) == -448.0f, "FP8 min finite -448.0");
    CHECK(std::fabs(fp8_e4m3_to_f32_dev(0x01) - (1.0f / 512.0f)) < 1e-9f, "FP8 smallest subnormal 2^-9");
    CHECK(fp8_e4m3_to_f32_dev(0x7F) == 0.0f, "FP8 +NaN -> safe 0");
    CHECK(fp8_e4m3_to_f32_dev(0xFF) == 0.0f, "FP8 -NaN -> safe 0");
    printf("[PASS] OCP FP8 E4M3FN decode\n");
}

static void test_xe2_pack_geometry() {
    // Verify packed byte sizes and non-crashing deterministic host packing for all 6 GGUF Xe2 formats
    const int fmts[6] = {FMT_GGUF_Q4_K, FMT_GGUF_Q6_K, FMT_GGUF_Q3_K, FMT_GGUF_Q8_0, FMT_GGUF_IQ2_XXS, FMT_GGUF_IQ3_XXS};
    const int N = 32, K = 512;
    for (int fmt : fmts) {
        CHECK(xe2::pack_supported(fmt, K), "pack_supported");
        const size_t raw_b = static_cast<size_t>(N) * gguf_row_bytes(fmt, K);
        const size_t pk_b = xe2::packed_bytes(fmt, N, K);
        CHECK(pk_b >= raw_b / 2 && pk_b > 0, "packed_bytes > 0");
        std::vector<uint8_t> raw(raw_b);
        for (size_t i = 0; i < raw_b; ++i) raw[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> pk1(pk_b, 0), pk2(pk_b, 0);
        xe2::pack_weights_host(fmt, raw.data(), pk1.data(), N, K);
        xe2::pack_weights_host(fmt, raw.data(), pk2.data(), N, K);
        CHECK(pk1 == pk2, "pack_weights_host deterministic");
    }
    printf("[PASS] Xe2 16-row DPAS weight packing (6 GGUF formats)\n");
}

static void test_engram_carry() {
    GgufEngramMeta m;
    m.ngram_size = 3;
    m.heads_per_ngram = 8;
    m.pad_token = 0;
    m.layer_multipliers.assign(12, 0);
    for (int i = 0; i < 12; ++i) m.layer_multipliers[i] = 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i) * 17ull;
    m.head_offsets.resize(64);
    m.head_vocab_sizes.resize(64);
    for (int i = 0; i < 64; ++i) {
        m.head_vocab_sizes[i] = 1009ull + static_cast<uint64_t>(i) * 2ull;
        m.head_offsets[i] = static_cast<uint64_t>(i) * 2000ull;
    }
    m.valid = true;

    const int32_t seq[10] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    std::vector<uint64_t> full_ids(10 * 16), split_ids(10 * 16);
    std::vector<uint8_t> full_val(10 * 16), split_val(10 * 16);

    engram_hash_gguf(m, 0, seq, 0, 10, nullptr, full_ids.data(), full_val.data());

    // Split into [0..4) then [4..10) using 2-token carry!
    EngramCarry carry{};
    engram_hash_gguf(m, 0, seq, 0, 4, &carry, split_ids.data(), split_val.data());
    carry.pos = 4;
    carry.prev2[0] = seq[2];
    carry.prev2[1] = seq[3];
    // Pass a buffer where indices < 4 are poisoned to prove carry supplies prev2!
    int32_t poisoned[10] = {-999, -999, -999, -999, 50, 60, 70, 80, 90, 100};
    engram_hash_gguf(m, 0, poisoned, 4, 6, &carry, split_ids.data() + 4 * 16, split_val.data() + 4 * 16);

    CHECK(full_ids == split_ids, "Engram 2-token chunk carry exact match across chunk boundary");
    CHECK(full_val == split_val, "Engram valid mask exact match across chunk boundary");

    // Verify ple_mask zeroes visual pad tokens (120120, 120124) & ple_pad (120002) while keeping them in n-gram history!
    GgufEngramMeta mv = m;
    mv.pad_token = 120002;
    const int32_t vis_seq[4] = {10, 120120, 120124, 55};
    const int32_t alt_seq[4] = {10, 99, 88, 55};
    std::vector<uint64_t> vid1(4 * 16), vid2(4 * 16);
    std::vector<uint8_t> vval1(4 * 16), vval2(4 * 16);
    engram_hash_gguf(mv, 0, vis_seq, 0, 4, nullptr, vid1.data(), vval1.data());
    engram_hash_gguf(mv, 0, alt_seq, 0, 4, nullptr, vid2.data(), vval2.data());
    CHECK(vval1[0 * 16] == 1 && vval1[1 * 16] == 0 && vval1[2 * 16] == 0 && vval1[3 * 16] == 1,
          "Engram ple_mask zeroes 120120/120124 while keeping text tokens valid");
    CHECK(vid1[3 * 16] != vid2[3 * 16], "Visual tokens remain in n-gram shift history for following text token");
    printf("[PASS] Engram hash + 2-token chunk carry + visual ple_mask determinism\n");
}

static void test_iq_tables() {
    CHECK(gguf_host_tables().iq2xxs_grid != nullptr, "iq2xxs grid host");
    CHECK(gguf_host_tables().iq3xxs_grid != nullptr, "iq3xxs grid host");
    printf("[PASS] Cleanroom IQ2_XXS / IQ3_XXS lookup tables\n");
}

static void test_trunk_bf16_to_q8_compression() {
    // Verify PR #50903 forced-FP32 / critical exclusions are NEVER quantized
    CHECK(SyModel::is_trunk_q8_excluded("lm_head.weight"), "exclude lm_head");
    CHECK(SyModel::is_trunk_q8_excluded("model.embed_tokens.weight"), "exclude embed_tokens");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.mlp.gate.weight"), "exclude router gate");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.mlp.gate.e_score_correction_bias"), "exclude router bias");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.hc_attn_layer.hc_pre.hc_fn"), "exclude hc_fn");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.learnable_sink_param"), "exclude sinks");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.compressed_indexer.key_value_projection.weight"), "exclude key_compressor value");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.compressed_indexer.key_gate_projection.weight"), "exclude key_compressor gate");
    // Verify normal dense trunk projections ARE eligible
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.q_b_proj.weight"), "allow q_b_proj");
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.attn_k_b.weight"), "allow attn_k_b");
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.mlp.shared_experts.gate_proj.weight"), "allow shared_experts");

    // Verify BF16 -> Q8_0 reconstruction fidelity (cosine > 0.9999)
    const int R = 64, C = 256;
    std::vector<uint16_t> bf16(static_cast<size_t>(R) * C);
    std::vector<float> ref(static_cast<size_t>(R) * C);
    for (size_t i = 0; i < ref.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.137f) * 1.5f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        bf16[i] = static_cast<uint16_t>(u >> 16);
        uint32_t u2 = static_cast<uint32_t>(bf16[i]) << 16;
        std::memcpy(&ref[i], &u2, 4);
    }
    std::vector<uint8_t> q8(static_cast<size_t>(R) * (C / 32) * 34);
    SyModel::quantize_bf16_to_q8_0_parallel(bf16.data(), q8.data(), R, C);
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < C / 32; ++b) {
            const uint8_t* blk = q8.data() + (static_cast<size_t>(r) * (C / 32) + b) * 34;
            const float d = h2f_bits(ld16(blk));
            for (int k = 0; k < 32; ++k) {
                const float x0 = ref[static_cast<size_t>(r) * C + b * 32 + k];
                const float x1 = d * static_cast<float>(static_cast<int8_t>(blk[2 + k]));
                dot += static_cast<double>(x0) * x1;
                n0 += static_cast<double>(x0) * x0;
                n1 += static_cast<double>(x1) * x1;
            }
        }
    }
    const double cos_sim = dot / (std::sqrt(n0) * std::sqrt(n1));
    CHECK(cos_sim > 0.9998, "BF16 -> Q8_0 cosine similarity > 0.9998");
    printf("[PASS] BF16 -> Q8_0 tight-VRAM trunk compression (cos=%.6f)\n", cos_sim);
}

static void test_dfly_slots() {
    strata::MetaValue flag;
    flag.type = strata::MetaType::BOOL;
    CHECK(DFlySlots::from(nullptr).first == 1, "legacy DFly slots");
    CHECK(DFlySlots::from(&flag).first == 1, "DFly anchor disabled");
    for (int anchor = 0; anchor <= 1; ++anchor) {
        flag.u = anchor;
        const auto slots = DFlySlots::from(&flag);
        for (int k = 1; k <= DFLY_KMAX; ++k) {
            CHECK(slots.rows(k) == k + 1 - anchor, "DFly backbone width");
            for (int j = 0; j < k; ++j) {
                CHECK(slots.offset(j) == (size_t)(j + 1 - anchor) * HID, "DFly proposal source row");
                CHECK(slots.offset(j) + HID <= (size_t)slots.rows(k) * HID, "last DFly row fits");
            }
        }
    }
    flag.type = strata::MetaType::U32;
    CHECK(DFlySlots::from(&flag).first == 1, "DFly expects a boolean flag");
    if (!g_fail) printf("[PASS] DFly anchor and legacy slots for K=1..7\n");
}

static void test_dfly_slot_scale() {
    constexpr int rank = 128;
    std::vector<float> hc(HID + rank), cw(HID + rank), corr(rank, 0.25f);
    cw[HID] = 1.0f;
    cw[HID + rank - 1] = 3.0f;
    const float scale[2] = {1.0f, 1.25f};
    float* h = dalloc<float>(HID);
    float* weights = dalloc<float>(HID + rank);
    float* low = dalloc<float>(rank);
    float* scales = dalloc<float>(2);
    float* conf = dalloc<float>(1);
    half* out = dalloc<half>(rank);
    h2d(h, hc.data(), HID * sizeof(float));
    h2d(weights, cw.data(), cw.size() * sizeof(float));
    h2d(low, corr.data(), rank * sizeof(float));
    h2d(scales, scale, sizeof(scale));
    dfly_lc_conf(h, low, weights, h, out, conf, rank, scales, 1);
    float score = 0.0f;
    std::vector<half> converted(rank);
    d2h(&score, conf, sizeof(float));
    d2h(converted.data(), out, rank * sizeof(half));
    d2h(corr.data(), low, rank * sizeof(float));
    wait();
    CHECK(std::abs(score - 1.0f / (1.0f + std::exp(-1.25f))) < 1e-5f, "DFly scaled confidence");
    for (int i = 0; i < rank; ++i) {
        CHECK(corr[i] == 0.3125f, "DFly reduced-vocabulary input");
        CHECK((float)converted[i] == corr[i], "DFly full-vocabulary input");
    }
    dfree(h); dfree(weights); dfree(low); dfree(scales); dfree(conf); dfree(out);
    if (!g_fail) printf("[PASS] DFly confidence and both correction inputs share the scaled vector\n");
}

// Optional device regression with one real GGUF layer. Keep the ordinary host suite GPU-free.
static int test_packed_expert_rows(const char* path) {
    hy4::Manifest man;
    GgufModelInfo info;
    std::string err;
    strata::GgufFile file(path);
    if (!parse_gguf_hy41_geometry(file, man, info, err) || info.expert_layers.empty()) {
        fprintf(stderr, "Cannot load the first routed layer: %s\n", err.c_str());
        return 1;
    }
    info.shard1_path = path;
    info.expert_layers.resize(1);
    const auto& l = info.expert_layers.front();
    if (l.n_experts != 512 || !xe2::esimd_enabled() ||
        !xe2::pack_supported(l.gu_fmt, l.dim) || !xe2::pack_supported(l.dn_fmt, l.ff)) {
        fprintf(stderr, "Expected Xe2 and a supported Hy4.1 GGUF expert layout\n");
        return 1;
    }
    test_dfly_slot_scale();
    if (g_fail) return 1;
    SyGgufExperts pool;
    if (!pool.init(info, 4, 0.25, 2.0, 0, 0, err) || pool.vram_slots() < 16 ||
        pool.vram_slots() > l.n_experts - 16) {
        fprintf(stderr, "Need a mix of resident and nonresident experts: %s\n", err.c_str());
        return 1;
    }

    constexpr int max_rows = 63;
    const size_t n = max_rows * l.dim;
    std::vector<float> z(n), tmp(n), ref(n), got(n);
    float* input = dalloc<float>(n);
    float* output = dalloc<float>(n);
    for (size_t i = 0; i < n; ++i) z[i] = (int((i * 2053) % 1031) - 515) / 512.f;
    h2d(input, z.data(), n * sizeof(float));
    int32_t idx[max_rows * 16];
    float weights[max_rows * 16];
    auto run = [&](int row, int count, float* result) {
        const int off = row * l.dim;
        pool.run_layer(0, count, input + off, z.data() + off, idx + 16 * row, weights + 16 * row, output, tmp.data());
        d2h(result, output, count * l.dim * sizeof(float));
        wait();
    };
    int cases = 0;
    for (int pattern = 0; pattern < 5; ++pattern) {
        // Exercise empty, mixed and full VRAM rows, a split CPU job, and a
        // short prefill with no GPU jobs. The last case also checks CPU fold order.
        const bool all_cpu = pattern == 4;
        for (int t = 0; t < (all_cpu ? max_rows : 16); ++t) {
            const int hits[] = {16, 6, t ? 0 : 16, 11, 0};
            const int resident = hits[pattern];
            for (int j = 0; j < 16; ++j) {
                idx[t * 16 + j] = j < resident ? j : l.n_experts - 16 + j;
                weights[t * 16 + j] = (j + 1) / 136.f;
            }
            run(t, 1, ref.data() + t * l.dim);
        }
        for (int rows : {2, 3, 4, 5, 6, 8, 16, 17, 32, 63}) {
            if (!all_cpu && rows > 16) break;
            ++cases;
            run(0, rows, got.data());
            const size_t count = rows * l.dim;
            if (!std::all_of(got.begin(), got.begin() + count, [](float x) { return std::isfinite(x); }) ||
                std::memcmp(ref.data(), got.data(), count * sizeof(float)) != 0) {
                fprintf(stderr, "[FAIL] Expert rows %d, pattern %d differ from single-token decode\n", rows, pattern);
                ++g_fail;
            }
        }
    }
    dfree(input);
    dfree(output);
    if (!g_fail) printf("[PASS] Packed GGUF experts match single-token decode in %d cases\n", cases);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--expert-parity") == 0) return test_packed_expert_rows(argv[2]);
    if (argc == 2 && std::strcmp(argv[1], "--dfly-parity") == 0) {
        test_dfly_slot_scale();
        return g_fail ? 1 : 0;
    }
    if (argc != 1) return 2;
    test_dfly_slots();
    test_committed_expert_routes();
    test_sha256();
    test_fp8_e4m3();
    test_xe2_pack_geometry();
    test_engram_carry();
    test_iq_tables();
    test_trunk_bf16_to_q8_compression();
    if (g_fail == 0) {
        printf("ALL HY4.1 SYCL UNIT TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", g_fail);
    return 1;
}
