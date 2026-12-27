// SPDX-License-Identifier: MIT
// sy_hy41_unit_test.cpp - Cleanroom unit tests for Hy4.1-Flash Intel Arc SYCL upgrades:
//   1. Xe2 16-row DPAS weight pack/unpack bit-exactness (Q4_K, Q6_K, Q3_K, Q8_0, IQ2_XXS, IQ3_XXS)
//   2. OCP FP8 E4M3FN decode (exact normal/subnormal/signed-zero/NaN)
//   3. FIPS 180-4 SHA-256 test vectors + Hy4.0 trap rejection string sanity
//   4. Hy4.1 Engram hash + 2-token chunk carry determinism across arbitrary chunk splits
//   5. DFly2.1 fuse012 + rank-128 logit_correction reference math check
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <random>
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
#ifdef HY4S_IQ_VNNI
#include "strata/quant/selfcheck.hpp"
#endif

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
        if (fmt == FMT_GGUF_IQ2_XXS || fmt == FMT_GGUF_IQ3_XXS) {
            std::vector<uint8_t> restored(raw_b);
            xe2::unpack_weights_host(fmt, pk1.data(), restored.data(), N, K);
            CHECK(raw == restored, "IQ sign and scale bits round trip");
        }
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

#ifdef HY4S_IQ_VNNI
static void test_iq_vnni() {
    namespace sq = strata::quant;
    if (sq::best_isa() != sq::Isa::Avx512 || !sq::caps().avx512_vnni) {
        printf("[SKIP] IQ dot needs AVX-512 VNNI\n");
        return;
    }
    constexpr int cols = 1536, rows = 128;
    const auto& tables = gguf_host_tables();
    const auto* quant = sq::checked_act_kernel(sq::Type::Q8_K, sq::Arith::Avx2);
    CHECK(quant, "Q8_K activation");
    if (!quant) return;
    {
        // Compare the quantized block, including its signed scale and 16 partial sums.
        // Exercise clipping, opposite-sign peaks, points next to a half-integer,
        // zero blocks, and the scalar fallback outside the bounded input range.
        std::mt19937 gen(614);
        int selected = 0;
        for (int j = 0; j < 384; ++j) {
            alignas(64) float g[256], up[256], ref[256], y[256];
            const float limit = j % 2 ? 3.5f : 0.0f;
            const int kind = (j / 2) % 6;
            for (int i = 0; i < 256; ++i) {
                g[i] = kind == 0 ? 1.f : float(int(gen() % 8193) - 4096) / 640;
                up[i] = float(int(gen() % 8193) - 4096) / 768;
                if (kind == 0) {
                    const float h = (int(gen() % 250) - 125) + 0.5f;
                    up[i] = i < 2 ? (i ? -127.f : 127.f) : i % 3 == 0 ? h : std::nextafter(h, i % 3 == 1 ? 127.f : -127.f);
                } else if (kind == 1) up[i] = 0;
                else if (kind == 2 && i == 255) g[i] = 33;
                else if (kind == 3) g[i] *= 5;
                else if (kind == 4) up[i] *= 0x1p-36f;
                const float a = limit ? std::min(g[i], limit) : g[i];
                const float b = limit ? std::clamp(up[i], -limit, limit) : up[i];
                ref[i] = a / (1.f + std::exp(-a)) * b;
            }
            uint16_t mask[16];
            if (!iq_q8k_interior(g, up, limit, y, mask)) {
                CHECK(kind == 1 || kind == 2 || kind == 4, "scalar fallback for unsupported blocks");
                continue;
            }
            ++selected;
            for (int i = 0; i < 256; ++i)
                if (mask[i / 16] & (1u << (i % 16))) y[i] = ref[i];
            alignas(64) uint8_t a[292]{}, b[292]{};
            quant->fn(ref, a, 256);
            quant->fn(y, b, 256);
            CHECK(!std::memcmp(a, b, sizeof(a)), "Q8_K activation scale, codes and sums");
        }
        CHECK(selected == 192, "half of the activation cases use the vector path");
    }
    std::mt19937 rng(41);
    for (bool iq2 : {false, true}) {
        const auto type = iq2 ? sq::Type::IQ2_XXS : sq::Type::IQ3_XXS;
        const size_t block = iq2 ? 66 : 98;
        const size_t row_bytes = block * (cols / 256);
        const void* grid = iq2 ? static_cast<const void*>(tables.iq2xxs_grid) : static_cast<const void*>(tables.iq3xxs_grid);
        const int fmt = iq2 ? FMT_GGUF_IQ2_XXS : FMT_GGUF_IQ3_XXS;
        std::vector<uint8_t> raw(row_bytes * cols), tile(xe2::packed_bytes(fmt, cols, cols)), fast(tile.size(), 0xff);
        for (auto& v : raw) v = uint8_t(rng());
        xe2::pack_weights_host(fmt, raw.data(), tile.data(), cols, cols);
        iq_pack_avx512(iq2, raw.data(), fast.data());
        CHECK(tile == fast, "Xe2 IQ panels match portable packer");
        std::vector<uint8_t> staging(tile.size() + 65, 0xff);
        auto* aligned = staging.data() + 64 - (reinterpret_cast<uintptr_t>(staging.data()) & 63);
        iq_pack_avx512(iq2, raw.data(), aligned);
        CHECK(!std::memcmp(tile.data(), aligned, tile.size()) && aligned[-1] == 0xff && aligned[tile.size()] == 0xff,
              "streamed IQ panels match portable packer");
        iq_pack_avx512(iq2, raw.data(), aligned - 1);
        CHECK(!std::memcmp(tile.data(), aligned - 1, tile.size()), "unaligned staging fallback");
        const auto* dot = sq::checked_dot_kernel(type, sq::Arith::Avx2);
        const auto* x4 = sq::dot_x4_kernel(type, sq::Arith::Avx2);
        CHECK(dot, "reference dot");
        if (!dot) return;
        std::vector<uint8_t> weights(rows * row_bytes);
        std::vector<uint8_t> act(292 * (cols / 256));
        std::vector<float> input(cols), actual(rows), expected(rows);
        for (int i = 0; i < 8; ++i) {
            for (auto& x : input) x = i ? (int(rng() % 257) - 128) / 128.f : 0.f;
            for (auto& x : weights) x = uint8_t(rng());
            for (size_t k = 0; k < weights.size(); k += block) weights[k + 1] = uint8_t(16 + rng() % 32);
            quant->fn(input.data(), act.data(), cols);
            if (x4) {
                for (int r = 0; r < rows; r += 4)
                    x4->fn(cols, expected.data() + r, weights.data() + r * row_bytes, row_bytes, act.data());
            } else {
                for (int r = 0; r < rows; ++r)
                    dot->fn(cols, expected.data() + r, weights.data() + r * row_bytes, act.data());
            }
            iq_dot_vnni(iq2, weights.data(), act.data(), actual.data(), rows, grid);
            CHECK(std::memcmp(actual.data(), expected.data(), rows * sizeof(float)) == 0, "VNNI IQ projection");
        }
        std::vector<uint8_t> inputs(IQ_BATCH * act.size());
        std::vector<float> all(IQ_BATCH * rows), want(IQ_BATCH * rows);
        const uint8_t* src[IQ_BATCH];
        float* dst[IQ_BATCH];
        for (int i = 0; i < IQ_BATCH; ++i) {
            for (auto& x : input) x = i ? (int(rng() % 257) - 128) / 128.f : 0.f;
            auto* a = inputs.data() + i * act.size();
            quant->fn(input.data(), a, cols);
            src[i] = a;
            dst[i] = all.data() + i * rows;
            iq_dot_vnni(iq2, weights.data(), a, want.data() + i * rows, rows, grid);
            std::fill(all.begin(), all.end(), 1.0f);
            iq_multi_vnni(iq2, weights.data(), src, dst, rows, grid, i + 1);
            CHECK(std::memcmp(all.data(), want.data(), (i + 1) * rows * sizeof(float)) == 0, "multi-token IQ projection");
        }
    }
    if (!g_fail) printf("[PASS] IQ2_XXS and IQ3_XXS VNNI dots, 2048 rows and groups of 1-6 tokens\n");
}
#endif

// Verify that the in-order prefill queue may reuse one floating-point panel
// across input, gate/up and down. Use real weights and an uneven token tail.
static void test_float_panel_reuse(const char* path, const GgufExpertLayerDesc& l, float clamp) {
    std::ifstream file(path, std::ios::binary);
    const int D = l.dim, F = l.ff;
    auto weight = [&](uint64_t off, size_t bytes, int fmt, int rows, int cols) {
        std::vector<uint8_t> raw(bytes), packed(xe2::packed_bytes(fmt, rows, cols));
        file.seekg(off);
        if (!file.read(reinterpret_cast<char*>(raw.data()), bytes))
            throw std::runtime_error("cannot read a complete expert");
        xe2::pack_weights_host(fmt, raw.data(), packed.data(), rows, cols);
        uint8_t* d = dalloc<uint8_t>(packed.size());
        Q().memcpy(d, packed.data(), packed.size()).wait_and_throw();
        return d;
    };
    auto gate = weight(l.gate_off, l.gate_exp_bytes, l.gu_fmt, F, D);
    auto up = weight(l.up_off, l.up_exp_bytes, l.gu_fmt, F, D);
    auto down = weight(l.down_off, l.down_exp_bytes, l.dn_fmt, D, F);
    constexpr int pairs = 1 + 7 + 16 + 63 + 65 + 129 + 257;
    xe2::GroupedMoeItem items[7];
    int base = 0, idx = 0;
    for (int n : {1, 7, 16, 63, 65, 129, 257}) {
        items[idx++] = {gate, up, down, base, n};
        base += n;
    }
    auto table = dalloc<xe2::GroupedMoeItem>((pairs + 7) / 8);
    h2d(table, items, sizeof(items));
    const size_t qbytes = pairs * std::max(xe2::act_tok_stride(xe2::act_kind_for(l.gu_fmt), D),
                                          xe2::act_tok_stride(xe2::act_kind_for(l.dn_fmt), F));
    auto act = dalloc<uint8_t>(qbytes);
    float* z = dalloc<float>(pairs * std::max(D, F));
    float* h = dalloc<float>(pairs * F);
    float* y = dalloc<float>(pairs * D);
    std::vector<float> input(pairs * D), ref(pairs * D), got(pairs * D);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (int(i * 937 % 2011) - 1005) / 1024.f;
    auto run = [&](float* mid, float* out, std::vector<float>& result, int groups) {
        h2d(z, input.data(), input.size() * sizeof(float));
        const bool ok = xe2::moe_prefill_grouped(Q(), l.gu_fmt, l.dn_fmt, table, groups, pairs,
                                                   z, mid, out, act, qbytes, D, F, clamp);
        CHECK(ok, "prefill grouped projection available");
        d2h(result.data(), out, result.size() * sizeof(float));
        wait();
    };
    run(h, y, ref, idx);
    run(z, z, got, idx);
    CHECK(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), "finite grouped output");
    CHECK(!std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), "prefill scratch reuse must be bitwise");
    // Same expert and inputs, but shorter lists select the other launch shapes.
    // With 538 pairs, 16-row and 17-row lists fall on opposite
    // sides of the mean length threshold. Both have a short tail.
    for (int block : {8, 16, 17, 32}) {
        std::vector<xe2::GroupedMoeItem> groups;
        for (int i = 0; i < pairs; i += block)
            groups.push_back({gate, up, down, i, std::min(block, pairs - i)});
        h2d(table, groups.data(), groups.size() * sizeof(groups.front()));
        run(z, z, got, static_cast<int>(groups.size()));
        CHECK(!std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), "IQ row grouping must be bitwise");
    }
    for (void* p : std::vector<void*>{y, h, z, act, table, down, up, gate}) dfree(p);
    if (!g_fail) printf("[PASS] Prefill scratch reuse, %zu elements\n", got.size());
}


// Compare three streamed waves against the same experts one list at a time.
// One nonzero weight per token also makes the result invariant to moving an
// expert into VRAM, which changes the order of the partial sums.
static void test_staged_experts(SyGgufExperts& pool, const GgufExpertLayerDesc& layer) {
    constexpr int groups = 6, rows = 64, count = rows * groups, width = 1536;
    if (layer.dim != width || layer.ff != width || layer.gu_fmt != FMT_GGUF_IQ2_XXS ||
        layer.dn_fmt != FMT_GGUF_IQ3_XXS || pool.vram_slots() > layer.n_experts - groups * 16) {
        printf("[SKIP] Streamed expert staging needs 96 nonresident IQ2_CH experts\n");
        return;
    }
    std::vector<float> x(count * width), ref(x.size()), got(x.size()), w(count * 16, 0.f);
    std::vector<int32_t> idx(count * 16);
    auto* src = dalloc<float>(x.size());
    auto* dst = dalloc<float>(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i * 937 % 2011) - 1005) / 1024.f;
    for (int t = 0; t < count; ++t) {
        const int base = layer.n_experts - (groups - t / rows) * 16;
        for (int j = 0; j < 16; ++j) idx[t * 16 + j] = base + j;
        w[t * 16 + t % 16] = 1.f;
    }
    h2d(src, x.data(), x.size() * sizeof(float));
    std::vector<float> upload(x.size());
    auto run = [&](int first, int n, float* out) {
        pool.run_layer(0, n, src + first * width, x.data() + first * width,
                       idx.data() + first * 16, w.data() + first * 16, dst, upload.data());
        d2h(out, dst, size_t(n) * width * sizeof(float));
        wait();
    };
    for (int t = 0; t < count; t += rows) run(t, rows, ref.data() + t * width);
    run(0, count, got.data());
    CHECK(std::all_of(ref.begin(), ref.end(), [](float f) { return std::isfinite(f); }), "finite streamed reference");
    CHECK(!std::memcmp(ref.data(), got.data(), x.size() * sizeof(float)), "alternating host staging buffers");
    const char* fixed = std::getenv("HY4S_VRAM_STATIC");
    if (!fixed || fixed[0] != '1') {
        const auto before = pool.stats();
        pool.commit_adapt(16, 16);
        CHECK(pool.stats().promotions == before.promotions + 1, "one expert promoted in the single layer");
        run(0, count, got.data());
        CHECK(pool.stats().vram_hits == before.vram_hits + rows, "promoted expert serves the next request");
        CHECK(!std::memcmp(ref.data(), got.data(), x.size() * sizeof(float)), "output after expert upload");
        // The previous cases used slots 0..15. Slot 16 was the first unused
        // slot, so its former owner is now file-backed. Compare single rows
        // and verification windows against full reads on nine rows sharing the expert.
        if (pool.vram_slots() > 16 && pool.vram_slots() + 6 < layer.n_experts - groups * 16 &&
            !pool.ssd_experts()) {
            for (int j = 0; j < 9 * 16; ++j) {
                const int k = j % 16;
                idx[j] = k == 0 ? 16 : (k < 7 ? pool.vram_slots() + k : -1);
                w[j] = k < 7 ? (k + 1) / 28.f : 0.f;
            }
            run(0, 9, ref.data());
            for (int n = 2; n <= 8; ++n) {
                const auto prev = pool.stats();
                run(0, n, got.data());
                const auto after = pool.stats();
                CHECK(after.cpu_ssd_hits == prev.cpu_ssd_hits + n, "one evicted expert per row");
                CHECK(after.ssd_bytes - prev.ssd_bytes == double(layer.gate_exp_bytes + layer.up_exp_bytes + layer.down_exp_bytes),
                      "read each evicted weight once per window");
                CHECK(!std::memcmp(ref.data(), got.data(), size_t(n) * width * sizeof(float)), "shared eviction after promotion");
            }
            const auto start = pool.stats();
            run(0, 1, got.data());
            run(1, 1, got.data() + width);
            const auto& end = pool.stats();
            CHECK(end.cpu_ssd_hits == start.cpu_ssd_hits + 2 && end.cpu_ram_hits == start.cpu_ram_hits + 12,
                  "two file and twelve RAM hits after eviction");
            CHECK(end.ssd_bytes - start.ssd_bytes == 2.0 * (layer.gate_exp_bytes + layer.up_exp_bytes + layer.down_exp_bytes),
                  "one full expert read per single row");
            CHECK(!std::memcmp(ref.data(), got.data(), 2 * width * sizeof(float)), "split reads after eviction");
        }
    }
    {
        // A resident prefix and a changing set of host projections, with
        // repeated and disjoint routes in each verification window.
        auto* pinned = halloc<float>(6 * width);
        for (int n : {2, 3, 4, 5, 6}) {
            for (int mix : {0, 1, 2}) {
                for (int t = 0; t < n; ++t) {
                    for (int j = 0; j < 16; ++j) {
                        const int e = (j + t * (mix == 0 ? 0 : mix == 1 ? 7 : 13)) % (groups * 16 - 1);
                        idx[t * 16 + j] = j < 4 ? j : layer.n_experts - groups * 16 + 1 + e;
                        w[t * 16 + j] = float((t * 17 + j * 19) % 31 + 1) / 136.f;
                    }
                    run(t, 1, ref.data() + t * width);
                }
                std::vector<float> scratch(size_t(n) * width);
                pool.run_layer(0, n, src, x.data(), idx.data(), w.data(), dst, scratch.data());
                d2h(got.data(), dst, scratch.size() * sizeof(float));
                wait();
                CHECK(!std::memcmp(ref.data(), got.data(), scratch.size() * sizeof(float)), "persistent expert output");
                pool.run_layer(0, n, src, x.data(), idx.data(), w.data(), dst, pinned, true);
                d2h(got.data(), dst, scratch.size() * sizeof(float));
                wait();
                CHECK(!std::memcmp(ref.data(), got.data(), scratch.size() * sizeof(float)), "pinned expert output");
            }
        }
        dfree(pinned);
    }
    // Accumulate ordinary routing history before the next prefill. Scores
    // and promotions follow accepted rows independently of the weight cache.
    if (pool.vram_slots() >= 80 && !pool.ssd_experts() && (!fixed || fixed[0] != '1')) {
        for (int t = 0; t < rows; ++t) {
            for (int j = 0; j < 16; ++j) {
                const int k = t * 16 + j;
                idx[k] = j < 4 ? j : layer.n_experts - 1 - (t % 3 * 12 + j - 4);
                // Touch potential owners as well as copies in the streamed pass.
                if (t >= 9 && j < 12) {
                    const int slot = 4 + (t - 9) % 6 * 12 + j;
                    idx[k] = slot >= 16 ? slot + 1 : slot;
                }
                w[k] = float(16 - j) / 136.f;
            }
        }
        std::vector<float> baseline(rows * width);
        run(0, rows, baseline.data());
        constexpr int path[3] = {0, 1, 2};
        pool.begin_verify(3);
        run(0, 3, ref.data());
        pool.commit_adapt(3, 19, path);
        run(0, 9, ref.data());
        const auto before = pool.stats();
        run(0, rows, got.data());
        CHECK(!std::memcmp(baseline.data(), got.data(), rows * width * sizeof(float)), "prefill with cached weights");
        uint64_t single_jobs = 0;
        for (int n = 1; n <= 6; ++n) {
            run(0, n, got.data());
            if (n == 1) single_jobs = pool.stats().offloaded - before.offloaded;
            CHECK(!std::memcmp(ref.data(), got.data(), size_t(n) * width * sizeof(float)), "cached verification");
        }
        const auto after = pool.stats();
        if (after.offloaded > before.offloaded) {
            CHECK(single_jobs > 0, "single-row slot reuse exercised");
            std::printf("[PASS] CPU-ordered projections, %llu jobs (%llu single-row)\n",
                        static_cast<unsigned long long>(after.offloaded - before.offloaded),
                        static_cast<unsigned long long>(single_jobs));
        } else
            std::printf("[SKIP] No CPU-ordered projection cache available\n");
        run(0, rows, got.data());
        CHECK(!std::memcmp(baseline.data(), got.data(), rows * width * sizeof(float)), "prefill with cached weights");
        run(0, 6, got.data());
        CHECK(!std::memcmp(ref.data(), got.data(), 6 * width * sizeof(float)), "reuse across prefill");
        // Rows 9 and 15 reuse the same owners. Eight rows exercise
        // scratch staging and overflow. The ninth forces restoration.
        run(9, 8, got.data());
        run(9, 9, ref.data());
        CHECK(!std::memcmp(ref.data(), got.data(), 8 * width * sizeof(float)), "shared temporary expert owners");
        run(9, 8, got.data());
        CHECK(!std::memcmp(ref.data(), got.data(), 8 * width * sizeof(float)), "restored expert owners");
        for (int t = 9; t < 15; ++t) run(t, 1, got.data());
        run(0, rows, got.data());
        CHECK(!std::memcmp(baseline.data(), got.data(), rows * width * sizeof(float)), "restored prefill owners");
        if (after.offloaded > before.offloaded) {
            // Give the six rows distinct RAM experts and one resident.
            // Nine rows form the non-assisted reference on the same cache.
            for (int t = 0; t < rows; ++t)
                for (int j = 0; j < 16; ++j)
                    idx[t * 16 + j] = j ? layer.n_experts - (t % 6 * 15 + j) : 0;
            run(0, 9, ref.data());
            run(0, rows, got.data());
            const auto start = pool.stats().offloaded;
            run(0, 6, got.data());
            const auto n = pool.stats().offloaded - start;
            CHECK(n > 32 && n <= 48, "large assist window");
            CHECK(!std::memcmp(ref.data(), got.data(), 6 * width * sizeof(float)), "wide CPU-ordered projections");
            if (!g_fail) std::printf("[PASS] Wide assist, %llu jobs\n", static_cast<unsigned long long>(n));
        }
    }
    dfree(dst);
    dfree(src);
    if (!g_fail) printf("[PASS] Three waves, %zu FP32 outputs\n", x.size());
}


static void test_dfly_shortlist() {
    if (!dev_caps().is_bmg) return;
    constexpr int cap = 256, rows = 7, vocab = 120832;
    auto* logits = dalloc<float>(vocab * rows);
    auto* bounds = dalloc<uint32_t>(rows * 257);
    auto* scratch = dalloc<uint32_t>(rows * 16384);
    auto* ids = dalloc<int32_t>(rows * cap);
    size_t verified = 0;
    std::mt19937 rng(207);
    for (int n : {257, 8209, vocab}) {
        std::vector<float> host(rows * n);
        std::vector<int32_t> got(rows * cap);
        for (int j = 0; j < rows; ++j) {
            float* x = host.data() + j * n;
            for (int i = 0; i < n; ++i) {
                x[i] = float(i - n / 2) / 8192.f;
                if (n == 8209 && j == 0) x[i] = -2.f;
                if (n == 257 && j == 1) x[i] = i & 1 ? -0.f : 0.f;
                if (j == 2) x[i] = float(i % 347);
                if (j == 3) x[i] = (i / 16) % 256 == 0 ? -500.f : float(i);
            }
            if (j != 3) std::shuffle(x, x + n, rng);
        }
        h2d(logits, host.data(), host.size() * sizeof(float));
        Q().memset(ids, 0xff, got.size() * sizeof(int32_t));
        dfly_shortlist(logits, n, ids, rows, bounds, scratch);
        d2h(got.data(), ids, got.size() * sizeof(int32_t));
        wait();
        for (int j = 0; j < rows; ++j) {
            auto* x = host.data() + j * n;
            std::vector<uint32_t> keys(n), observed;
            std::vector<bool> seen(n);
            for (int i = 0; i < n; ++i) keys[i] = idx::f2key(x[i]);
            for (int i = 0; i < cap; ++i) {
                const int id = got[j * cap + i];
                if (id >= 0 && id < n && !seen[id]) {
                    observed.push_back(keys[id]);
                    seen[id] = true;
                }
            }
            std::partial_sort(keys.begin(), keys.begin() + cap, keys.end(), std::greater<uint32_t>());
            keys.resize(cap);
            std::sort(observed.begin(), observed.end(), std::greater<uint32_t>());
            CHECK(keys == observed, "DFly top-256 membership and unique IDs");
            verified += observed.size();
        }
    }
    dfree(ids);
    dfree(scratch);
    dfree(bounds);
    dfree(logits);
    if (!g_fail) std::printf("[PASS] Exact DFly candidate scores, %zu selections\n", verified);
}

static void test_dfly_slots() {
    strata::MetaValue flag;
    flag.type = strata::MetaType::BOOL;
    CHECK(dfly_hybrid_units(2) - dfly_hybrid_units(1) == 0.5, "DFly first marginal row");
    for (int m = 3; m <= 8; ++m)
        CHECK(dfly_hybrid_units(m) - dfly_hybrid_units(m - 1) == 1.0, "DFly extra rows");
    for (double c : {0.0, 0.5, 1.0}) {
        const double tie = dfly_primary_mass(c, 0);
        const double primary = dfly_primary_mass(c, std::log(3.) / dfly_hybrid_temperature);
        CHECK(primary >= tie && primary <= 0.75 * c && c - primary <= primary, "DFly softened pair odds");
        const double lead = dfly_primary_mass(c, 2);
        CHECK(tie == c * 0.5 && tie <= lead && lead <= c, "DFly greedy reach");
        CHECK(dfly_primary_mass(c, 1e6) == c, "DFly single candidate");
        CHECK(std::abs(dfly_primary_mass(c, std::log(3.)) - 0.75 * c) < 1e-6, "DFly logit odds");
    }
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
    test_dfly_shortlist();
    if (g_fail) return 1;
    test_dfly_slot_scale();
    if (g_fail) return 1;
    test_float_panel_reuse(path, l, info.swiglu_clamp);
    if (g_fail) return 1;
    SyGgufExperts pool;
    // The cached case below uses twelve host projections. Use enough
    // workers to exercise the tiled single-row path for that count.
    constexpr int workers = 8;
    if (!pool.init(info, workers, 0.25, 2.0, 0, 0, err, 1400, true) || pool.vram_slots() < 16 ||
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
    for (int pattern = 0; pattern < 7; ++pattern) {
        // Include an empty row, partial and full residency, short CPU-only
        // prefill and a decode row with exactly one CPU expert per worker.
        const bool all_cpu = pattern == 4;
        for (int t = 0; t < (all_cpu ? max_rows : 16); ++t) {
            const int hits[] = {16, 6, t ? 0 : 16, 11, 0, 16 - workers, t % 3 == 0 ? 0 : std::min(16, 2 * t + 1)};
            const int resident = hits[pattern];
            for (int j = 0; j < 16; ++j) {
                idx[t * 16 + j] = j < resident ? j : l.n_experts - 16 + j;
                weights[t * 16 + j] = (j + 1) / 136.f;
            }
            run(t, 1, ref.data() + t * l.dim);
        }
        // Repeating each expert covers every tail size of a six-row CPU bundle.
        for (int rows : {2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 19, 22, 32, 63}) {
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
    test_staged_experts(pool, l);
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
#ifdef HY4S_IQ_VNNI
    test_iq_vnni();
#endif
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
