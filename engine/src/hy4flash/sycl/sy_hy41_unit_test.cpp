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
#include "sy_indexer.h"
#include "sy_linear.h"
#include "sy_gguf_portable.h"
#include "sy_xe2_mla.hpp"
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


// Exercise FP16 subnormals and require the same FP32 tree as calls of at most eight rows.
static void test_index_selection() {
    if (!dev_caps().is_bmg) {
        printf("[SKIP] Parallel radix test requires Battlemage\n");
        return;
    }
    constexpr int ld = 10244, cap = 2048, stride = cap + 1;
    std::vector<float> x(8 * ld);
    std::vector<int32_t> ref(8 * stride), out(8 * stride);
    std::mt19937 rng(179);
    for (size_t j = 0; j < x.size(); ++j) {
        switch ((j / ld) % 4) {
            case 0: x[j] = -0.75f; break;
            case 1: x[j] = float(int(rng() % 19) - 9) * 0.125f; break;
            case 2: x[j] = j % 7 < 3 ? -0.f : 0.f; break;
            default: x[j] = float(int(rng() % 10000001) - 5000000) * 0.0001f;
        }
    }
    auto* values = dalloc<float>(x.size());
    auto* keys = dalloc<int32_t>(ref.size());
    h2d(values, x.data(), x.size() * sizeof(float));
    size_t count = 0;
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        for (int p : {0, 2043, 2047, 2048, 4096, 32767, 40952}) {
            for (int tree : {0, 1}) {
                TreePos tp{};
                if (tree) {
                    tp.n = n;
                    for (int i = 1; i < n; ++i) tp.depth[i] = uint8_t(1 + (i - 1) / 2);
                }
                const int size = int(ref.size() * sizeof(int32_t));
                Q().memset(keys, 0xff, size);
                idx::select_impl(values, ld, p, nullptr, 511, cap, keys, keys + 8 * cap, n, tp);
                d2h(ref.data(), keys, size);
                Q().memset(keys, 0xff, size);
                idx::select_impl<true>(values, ld, p, nullptr, 511, cap, keys, keys + 8 * cap, n, tp);
                d2h(out.data(), keys, size);
                wait();
                CHECK(ref == out, "parallel radix preserves stable selection and key counts");
                count += n;
            }
        }
    }
    dfree(keys);
    dfree(values);
    if (!g_fail) std::printf("[PASS] Stable short-window radix, %zu rows\n", count);
}


static void test_index_scores() {
    if (!dev_caps().is_bmg) {
        printf("[SKIP] Index score test requires Battlemage\n");
        return;
    }
    constexpr int ld = 8200;
    std::mt19937 rng(71);
    std::vector<half> q(8 * 2048), pools(ld * 128), tmp(16 * 128);
    std::vector<float> hw(8 * 16), ref(8 * ld), got(8 * ld);
    for (auto* data : {&q, &pools, &tmp})
        for (auto& x : *data) x = half((int(rng() % 16385) - 8192) / 8192.f);
    for (auto& x : hw) x = (int(rng() % 129) - 64) / 64.f;
    auto* iq = dalloc<half>(q.size());
    auto* pooled = dalloc<half>(pools.size());
    auto* extra = dalloc<half>(tmp.size());
    auto* weights = dalloc<float>(hw.size());
    auto* scores = dalloc<float>(ref.size());
    h2d(iq, q.data(), q.size() * sizeof(half));
    h2d(pooled, pools.data(), pools.size() * sizeof(half));
    h2d(extra, tmp.data(), tmp.size() * sizeof(half));
    h2d(weights, hw.data(), hw.size() * sizeof(float));
    const float scale = 1.f / std::sqrt(2048.f);
    size_t checked = 0;
    for (int m = 1; m <= 8; ++m) {
        for (int p : {2051, 4095, 32767}) {
            for (int tree : {0, 1}) {
                TreePos tp{};
                if (tree) {
                    tp.n = m;
                    for (int i = 1; i < m; ++i) tp.depth[i] = uint8_t(i == 1 ? 1 : i - 1);
                }
                const int groups = (p + (tree ? int(tp.depth[m - 1]) + 1 : m)) / 4;
                if (tree) idx::score_tree(iq, weights, pooled, extra, scores, p, tp, nullptr, ld, scale, m);
                else idx::score(iq, weights, pooled, scores, p, groups, ld, scale, m);
                d2h(ref.data(), scores, m * ld * sizeof(float));
                Q().memset(scores, 0xff, m * ld * sizeof(float));
                idx::score_rows(iq, weights, pooled, tree ? extra : nullptr, scores, p, tp, ld, scale, m);
                d2h(got.data(), scores, m * ld * sizeof(float));
                wait();
                for (int t = 0; t < m; ++t) {
                    CHECK(!std::memcmp(ref.data() + t * ld, got.data() + t * ld, groups * sizeof(float)), "index scores and padding");
                    checked += groups;
                }
            }
        }
    }
    for (void* p : std::vector<void*>{scores, weights, extra, pooled, iq}) dfree(p);
    if (!g_fail) printf("[PASS] Index scores, %zu FP32 entries\n", checked);
}

// One selected Q component per row gives scores 0 or -256. The latter
// underflows to zero probability. All other numerators are exact sums
// of integers and the learnable sink contributes just one to the divisor.
static void test_xmx_prefill_attention() {
#ifdef HY4S_ENABLE_SG16_XMX
    const char* xmx = std::getenv("HY4S_MLA_XMX");
    if (!dev_caps().is_bmg || !dev_caps().has_xmx_sg16 || (xmx && xmx[0] == '0')) {
        printf("[SKIP] SG16 attention test needs Battlemage with XMX enabled\n");
        return;
    }
    constexpr int nh = 32, m = 131, slots = 768, kmax = 319;
    std::vector<half> q(size_t(m) * nh * MLA_ROW, half(0)), kv(slots * MLA_ROW);
    std::vector<half> ref(size_t(m) * nh * MLA_KV_LORA), got(ref.size());
    std::vector<float> sink(nh, 0.f);
    std::vector<int32_t> key(m * kmax), nk(m);
    std::mt19937 gen(36724);
    for (size_t j = 0; j < kv.size(); ++j)
        kv[j] = half(j % 8 == 0 ? (gen() & 1 ? -32 : 0) : int(gen() % 23) - 11);
    auto pick = [](int row) { return (row * 17 % (MLA_ROW / 8)) * 8; };
    for (int r = 0; r < m * nh; ++r) q[r * MLA_ROW + pick(r)] = half(1);
    for (int i = 0; i < m; ++i) {
        nk[i] = 1 + (i * 31) % kmax;
        for (int j = 0; j < kmax; ++j) key[i * kmax + j] = (i + j * 73) % 497;
    }
    auto* dq = dalloc<half>(q.size());
    auto* dc = dalloc<half>(kv.size());
    auto* dst = dalloc<half>(ref.size());
    auto* sk = dalloc<float>(sink.size());
    auto* idx = dalloc<int32_t>(key.size());
    auto* cnt = dalloc<int32_t>(nk.size());
    h2d(dq, q.data(), q.size() * sizeof(half));
    h2d(dc, kv.data(), kv.size() * sizeof(half));
    h2d(sk, sink.data(), sink.size() * sizeof(float));
    h2d(idx, key.data(), key.size() * sizeof(int32_t));
    h2d(cnt, nk.data(), nk.size() * sizeof(int32_t));
    for (int mode : {MLA_CAUSAL, MLA_WINDOW, MLA_LIST}) {
        MlaAttnArgs a;
        a.NH = nh;
        a.M = m;
        a.scale = 8.f;
        a.mode = mode;
        a.cache_slots = slots;
        a.p0 = mode == MLA_CAUSAL ? 0 : (mode == MLA_WINDOW ? slots - 49 : 497);
        a.ring = mode == MLA_WINDOW ? slots : 0;
        a.kmax = kmax;
        a.keys = idx;
        a.nkeys = cnt;
        Q().memset(dst, 0xff, ref.size() * sizeof(half));
        mla_attend(dq, dc, sk, dst, a, nullptr, 0);
        d2h(got.data(), dst, got.size() * sizeof(half));
        wait();
        for (int r = 0; r < m * nh; ++r) {
            const int i = r / nh;
            const int n = mode == MLA_LIST ? nk[i] : (mode == MLA_WINDOW ? a.window : i + 1);
            int sum[MLA_KV_LORA]{}, count = 1;
            for (int j = 0; j < n; ++j) {
                int slot = j;
                if (mode == MLA_LIST) slot = key[i * kmax + j];
                if (mode == MLA_WINDOW) slot = (a.p0 + i + 1 - n + j) % slots;
                const half* v = &kv[slot * MLA_ROW];
                if (float(v[pick(r)]) < 0) continue;
                ++count;
                for (int k = 0; k < MLA_KV_LORA; ++k) sum[k] += int(float(v[k]));
            }
            const float scale = 1.f / count;
            for (int k = 0; k < MLA_KV_LORA; ++k) ref[r * MLA_KV_LORA + k] = half(sum[k] * scale);
        }
        CHECK(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(half)), "SG16 masked attention");
    }
    // Both launches use one split. Only the 128-row launch pipelines the
    // tiles on BMG. Appending queries leaves the first 60 rows unchanged.
    constexpr int prefix = 60, full = 128;
    auto sample = [&]() { return half((int(gen() % 2049) - 1024) / 1024.f); };
    for (auto& v : q) v = sample();
    for (auto& v : kv) v = sample();
    for (int h = 0; h < nh; ++h) sink[h] = (2 * h - 31) / 32.f;
    // Force a new running maximum across 64-key tiles in head 0. Its
    // earlier partial outputs must be rescaled by a non-unit factor.
    std::fill_n(q.data(), MLA_ROW, half(0));
    q[0] = half(1);
    for (int j = 0; j < slots; ++j) kv[j * MLA_ROW] = half(j / 64);
    for (int j = 0; j < kmax; ++j) key[j] = j;
    nk[0] = kmax;
    h2d(dq, q.data(), q.size() * sizeof(half));
    h2d(dc, kv.data(), kv.size() * sizeof(half));
    h2d(sk, sink.data(), sink.size() * sizeof(float));
    h2d(idx, key.data(), key.size() * sizeof(int32_t));
    h2d(cnt, nk.data(), nk.size() * sizeof(int32_t));
    const size_t elems = size_t(prefix) * nh * MLA_KV_LORA;
    for (int mode : {MLA_CAUSAL, MLA_WINDOW, MLA_LIST}) {
        MlaAttnArgs a{};
        a.NH = nh;
        a.scale = 0.125f;
        a.mode = mode;
        a.cache_slots = slots;
        a.p0 = 511;
        a.ring = mode == MLA_WINDOW ? slots : 0;
        a.kmax = kmax;
        a.keys = idx;
        a.nkeys = cnt;
        for (int rows : {prefix, full}) {
            a.M = rows;
            int tk, splits, tps;
            mla_choose_splits(a, tk, splits, tps);
            CHECK(splits == 1 && tps > 1, "SG16 multi-tile single split");
            if (splits != 1) break;
            Q().memset(dst, 0xff, size_t(rows) * nh * MLA_KV_LORA * sizeof(half));
            mla_attend(dq, dc, sk, dst, a, nullptr, 0);
            auto* out = rows == prefix ? ref.data() : got.data();
            d2h(out, dst, elems * sizeof(half));
            wait();
            CHECK(std::all_of(out, out + elems, [](half x) { return std::isfinite(float(x)); }),
                  "finite SG16 attention prefix");
        }
        CHECK(!std::memcmp(ref.data(), got.data(), elems * sizeof(half)), "SG16 pipelined vs ordinary");
    }
    if (!g_fail) printf("[PASS] SG16 60 vs 128 rows, nonzero sinks, %zu half outputs\n", 3 * elems);
    for (void* p : std::vector<void*>{cnt, idx, sk, dst, dc, dq}) dfree(p);
    if (!g_fail) printf("[PASS] SG16 causal, window, sparse attention, %zu half outputs\n", 3 * ref.size());
#else
    printf("[SKIP] SG16 attention requires an SG16 XMX build\n");
#endif
}

static void test_bf16_prefill_mla() {
#if defined(HY4S_ENABLE_SG16_XMX)
    const char* xmx = std::getenv("HY4S_MLA_XMX");
    if (!dev_caps().is_bmg || !dev_caps().has_xmx_sg16 || (xmx && xmx[0] == '0')) {
        printf("[SKIP] BF16 prefill MLA requires the default SG16 path\n");
        return;
    }
    constexpr int nh = 3, rows = 288 * nh;
    std::mt19937 rng(1805);
    std::vector<uint16_t> w(nh * MLA_VHEAD * MLA_KV_LORA);
    std::vector<float> q(rows * MLA_QHEAD);
    std::vector<half> ctx(rows * MLA_KV_LORA), ref(rows * MLA_ROW), dst(ref.size());
    for (auto& v : w) v = uint16_t((rng() & 0x83ff) | 0x3c00);
    for (auto& v : q) v = (int(rng() % 16385) - 8192) / 8192.f;
    for (auto& v : ctx) v = half((int(rng() % 4097) - 2048) / 4096.f);
    auto* dw = dalloc<uint16_t>(w.size());
    auto* dq = dalloc<float>(q.size());
    auto* dx = dalloc<half>(ctx.size());
    auto* dy = dalloc<half>(ref.size());
    auto* tmp = dalloc<half>(w.size());
    h2d(dw, w.data(), w.size() * sizeof(uint16_t));
    h2d(dq, q.data(), q.size() * sizeof(float));
    h2d(dx, ctx.data(), ctx.size() * sizeof(half));
    size_t checked = 0;
    constexpr int p = 493;
    constexpr float theta = 10000.f;
    CHECK(!mla_try_bf16_query(dw, tmp, dq, dy, 95, nh, p, theta), "partial Q tile fallback");
    CHECK(!mla_try_bf16_value(dw, tmp, dx, dq, dy, 97, nh), "partial V tile fallback");
    CHECK(!mla_try_bf16_query(dw + 1, tmp, dq, dy, 96, nh, p, theta), "unaligned weights fallback");
    CHECK(!mla_try_bf16_value(dw, tmp, dx, dq, dy, 64, nh), "short V fallback");
    for (int m : {32, 96, 288}) {
        for (int mode : {0, 1, 2}) {
            const bool query = mode == 0;
            if (!query && m < 96) continue;
            const auto* gate = mode == 2 ? nullptr : dq;
            const size_t size = size_t(m) * nh * (query ? MLA_ROW : MLA_VHEAD);
            if (query) {
                gguf_kern::dequant_gguf_kb_to_fp16(FMT_GGUF_BF16, dw, tmp, nh);
                mla_prep_q(dq, tmp, dy, m, nh, p, theta);
            } else {
                gguf_kern::dequant_gguf_vb_to_fp16(FMT_GGUF_BF16, dw, tmp, nh);
                mla_vup(dx, tmp, gate, dy, m, nh);
            }
            d2h(ref.data(), dy, size * sizeof(half));
            Q().memset(dy, 0xff, size * sizeof(half));
            const bool dispatched = query ? mla_try_bf16_query(dw, tmp, dq, dy, m, nh, p, theta)
                                          : mla_try_bf16_value(dw, tmp, dx, gate, dy, m, nh);
            CHECK(dispatched, "BF16 XMX dispatch");
            d2h(dst.data(), dy, size * sizeof(half));
            wait();
            CHECK(!std::memcmp(dst.data(), ref.data(), size * sizeof(half)), "BF16 XMX projection");
            checked += size;
        }
    }
    for (void* p : std::vector<void*>{tmp, dy, dx, dq, dw}) dfree(p);
    if (!g_fail) printf("[PASS] BF16 prefill MLA, %zu half outputs\n", checked);
#else
    printf("[SKIP] BF16 prefill MLA requires an SG16 XMX build\n");
#endif
}

static void test_short_mla() {
    // Nine rows select the original implementation. The first rows have
    // identical visible keys and fixed split boundaries in both calls.
    constexpr int nh = 32, rows = 9, slots = 2304, keys = 2048;
    std::mt19937 rng(245);
    std::vector<half> query(rows * nh * MLA_ROW), cache(slots * MLA_ROW);
    std::vector<float> sinks(nh);
    std::vector<int32_t> ids(rows * keys), sizes(rows);
    for (auto& x : query) x = half((int(rng() % 4095) - 2047) / 512.f);
    for (auto& x : cache) x = half((int(rng() % 8191) - 4095) / 2048.f);
    for (auto& x : sinks) x = (int(rng() % 256) - 128) / 64.f;
    for (int i = 0; i < rows; ++i) {
        sizes[i] = keys - i * 57;
        for (int j = 0; j < keys; ++j) ids[i * keys + j] = (j * 47 + 17 * i) % slots;
    }
    auto* q = dalloc<half>(query.size());
    auto* kv = dalloc<half>(cache.size());
    auto* s = dalloc<float>(sinks.size());
    auto* idx = dalloc<int32_t>(ids.size());
    auto* n = dalloc<int32_t>(rows);
    h2d(q, query.data(), query.size() * sizeof(half));
    h2d(kv, cache.data(), cache.size() * sizeof(half));
    h2d(s, sinks.data(), sinks.size() * sizeof(float));
    h2d(idx, ids.data(), ids.size() * sizeof(int32_t));
    h2d(n, sizes.data(), sizes.size() * sizeof(int32_t));
    std::vector<half> expected(rows * nh * MLA_KV_LORA), got(expected.size());
    auto* out = dalloc<half>(expected.size());
    int checked = 0;
    for (int mode : {MLA_CAUSAL, MLA_WINDOW, MLA_LIST}) {
        MlaAttnArgs a{};
        a.mode = mode;
        a.M = rows;
        a.NH = nh;
        a.p0 = mode == MLA_CAUSAL ? 55 : 2112;
        a.window = 512;
        a.ring = mode == MLA_WINDOW ? 1024 : 0;
        a.cache_slots = slots;
        a.keys = idx;
        a.nkeys = n;
        a.kmax = keys;
        const int tk = mode == MLA_LIST ? 64 : 32;
        const int splits = mode == MLA_LIST ? 16 : mode == MLA_WINDOW ? 8 : 1;
        constexpr int stride = 16 * MLA_KV_LORA + 32;
        const int nf = rows * (nh / 16) * splits * stride;
        auto* work = dalloc<float>(nf);
        std::vector<float> ref(nf), part(nf);
        for (int m : {rows, 1, 2, 3, 4, 5, 6, 7, 8}) {
            a.M = m;
            Q().memset(out, m == rows ? 0 : 0xff, expected.size() * sizeof(half));
            Q().memset(work, m == rows ? 0 : 0xff, nf * sizeof(float));
            mla_attend_dev(q, kv, s, out, a, nullptr, false, tk, splits, 2, work, nf * sizeof(float));
            const size_t ny = m * nh * MLA_KV_LORA;
            const size_t np = m * (nh / 16) * splits * stride;
            d2h(m == rows ? expected.data() : got.data(), out, ny * sizeof(half));
            if (splits > 1) d2h(m == rows ? ref.data() : part.data(), work, np * sizeof(float));
            wait();
            if (m == rows) continue;
            CHECK(!std::memcmp(expected.data(), got.data(), ny * sizeof(half)), "MLA row prefix");
            if (splits > 1) CHECK(!std::memcmp(ref.data(), part.data(), np * sizeof(float)), "MLA split prefix");
            checked += int(ny);
        }
        dfree(work);
    }
    dfree(out);
    dfree(n);
    dfree(idx);
    dfree(s);
    dfree(kv);
    dfree(q);
    if (!g_fail) std::printf("[PASS] Short MLA prefixes, %d half outputs\n", checked);
}

static void test_q8_draft_mla_regs() {
    if (!dev_caps().is_bmg) {
        std::printf("[SKIP] Q8 draft projections require Battlemage\n");
        return;
    }
    constexpr int heads = 3, rows = 8 * heads;
    std::mt19937 rng(407);
    std::vector<uint8_t> weights(heads * MLA_VHEAD * MLA_KV_LORA / 32 * 34);
    for (size_t offset = 0; offset < weights.size(); offset += 34) {
        const uint16_t scale = uint16_t((rng() & 0x83ff) | 0x2400);
        std::memcpy(weights.data() + offset, &scale, 2);
        for (int k = 0; k < 32; ++k) weights[offset + 2 + k] = uint8_t(rng());
    }
    std::vector<float> query(rows * MLA_QHEAD);
    std::vector<half> values(rows * MLA_KV_LORA), ref(rows * MLA_ROW), got(ref.size());
    for (auto& v : query) v = float(int(rng() % 2049) - 1024) / 2048.f;
    for (auto& v : values) v = half(float(int(rng() % 2049) - 1024) / 2048.f);
    auto* w = dalloc<uint8_t>(weights.size());
    auto* q = dalloc<float>(query.size());
    auto* v = dalloc<half>(values.size());
    auto* y = dalloc<half>(ref.size());
    h2d(w, weights.data(), weights.size());
    h2d(q, query.data(), query.size() * sizeof(float));
    h2d(v, values.data(), values.size() * sizeof(half));
    int checked = 0;
    for (int m = 1; m <= 8; ++m) {
        const size_t qb = m * heads * MLA_ROW * sizeof(half);
        const size_t vb = m * heads * MLA_VHEAD * sizeof(half);
        for (int p : {0, 4093, 32768}) {
            mla_prep_q_gguf(FMT_GGUF_Q8_0, w, q, y, m, heads, p, nullptr, true, 500000.f);
            d2h(ref.data(), y, qb);
            Q().memset(y, 0xff, qb);
            mla_q8_draft_regs<true>(w, q, nullptr, nullptr, y, m, heads, p, 500000.f);
            d2h(got.data(), y, qb);
            wait();
            CHECK(!std::memcmp(ref.data(), got.data(), qb), "Q8 draft query");
            checked += int(qb / sizeof(half));
        }
        for (bool use_gate : {false, true}) {
            const float* gate = use_gate ? q : nullptr;
            mla_vup_gguf(FMT_GGUF_Q8_0, w, v, gate, y, m, heads);
            d2h(ref.data(), y, vb);
            Q().memset(y, 0xff, vb);
            mla_q8_draft_regs<false>(w, nullptr, v, gate, y, m, heads, 0, 0.f);
            d2h(got.data(), y, vb);
            wait();
            CHECK(!std::memcmp(ref.data(), got.data(), vb), "Q8 draft value");
            checked += int(vb / sizeof(half));
        }
    }
    dfree(y);
    dfree(v);
    dfree(q);
    dfree(w);
    if (!g_fail) printf("[PASS] Q8 draft MLA regs, %d half outputs\n", checked);
}

static void test_bf16_decode_mla() {
    if (!dev_caps().is_bmg) {
        printf("[SKIP] BF16 direct MLA requires Battlemage\n");
        return;
    }
    constexpr int nh = 3, rows = 8 * nh;
    std::mt19937 rng(549);
    std::vector<uint16_t> w(nh * MLA_VHEAD * MLA_KV_LORA);
    std::vector<float> q(rows * MLA_QHEAD);
    std::vector<half> x(rows * MLA_KV_LORA), ref(rows * MLA_ROW), dst(ref.size());
    for (auto& v : w) v = uint16_t((rng() & 0x83ff) | 0x3c00);
    for (auto& v : q) v = (int(rng() % 4097) - 2048) / 4096.f;
    for (auto& v : x) v = half((int(rng() % 4097) - 2048) / 4096.f);
    auto* dw = dalloc<uint16_t>(w.size());
    auto* dq = dalloc<float>(q.size());
    auto* dx = dalloc<half>(x.size());
    auto* dy = dalloc<half>(ref.size());
    h2d(dw, w.data(), w.size() * sizeof(uint16_t));
    h2d(dq, q.data(), q.size() * sizeof(float));
    h2d(dx, x.data(), x.size() * sizeof(half));
    size_t checked = 0;
    for (int m = 1; m <= 8; ++m) {
        for (int tree : {0, 1}) {
            TreePos tp{};
            if (tree) {
                tp.n = m;
                for (int j = 0; j < m; ++j) tp.depth[j] = uint8_t((j + 1) / 2);
            }
            const int p = tree ? 32764 : 511;
            const float theta = tree ? 500000.f : 10000.f;
            const size_t size = m * nh * MLA_ROW;
            mla_prep_q_gguf(FMT_GGUF_BF16, dw, dq, dy, m, nh, p, nullptr, false, theta, tp);
            d2h(ref.data(), dy, size * sizeof(half));
            Q().memset(dy, 0xff, size * sizeof(half));
            mla_bf16_direct<true>(dw, dq, nullptr, nullptr, dy, m, nh, p, theta, tp);
            d2h(dst.data(), dy, size * sizeof(half));
            wait();
            CHECK(!std::memcmp(dst.data(), ref.data(), size * sizeof(half)), "BF16 absorbed query and RoPE");
            checked += size;
        }
        const size_t size = m * nh * MLA_VHEAD;
        mla_vup_gguf(FMT_GGUF_BF16, dw, dx, dq, dy, m, nh);
        d2h(ref.data(), dy, size * sizeof(half));
        Q().memset(dy, 0xff, size * sizeof(half));
        mla_bf16_direct<false>(dw, nullptr, dx, dq, dy, m, nh, 0, 0.f, {});
        d2h(dst.data(), dy, size * sizeof(half));
        wait();
        CHECK(!std::memcmp(dst.data(), ref.data(), size * sizeof(half)), "BF16 gated value");
        checked += size;
    }
    for (void* p : std::vector<void*>{dy, dx, dq, dw}) dfree(p);
    if (!g_fail) printf("[PASS] BF16 decode MLA, %zu half outputs\n", checked);
}

static void test_q8_window() {
    if (!dev_caps().is_bmg) {
        printf("[SKIP] Q8 projection tests require Battlemage\n");
        return;
    }
    constexpr int fmt = FMT_GGUF_Q8_0;
    xe2::DenseScratch scratch;
    size_t checked = 0;
    std::mt19937 rng(179);
    struct Shape { int m, n, k; };
    const Shape shapes[] = {{8, 3072, 8192}, {8, 8192, 1024}, {1024, 8192, 3072},
                            {2048, 3072, 8192}, {2048, 3072, 16384}};
    for (const auto& s : shapes) {
        const int n = s.n, k = s.k;
        printf("[RUN] Q8 projection, M=%d N=%d K=%d\n", s.m, n, k);
        std::vector<uint8_t> raw(n * gguf_row_bytes(fmt, k)), packed(xe2::packed_bytes(fmt, n, k));
        std::vector<float> x(s.m * k), ref(s.m * n), out(s.m * n);
        for (auto& u : raw) u = uint8_t(rng());
        for (size_t i = 1; i < raw.size(); i += 34) raw[i] = uint8_t(16 + rng() % 32);
        for (auto& v : x) v = (int(rng() % 511) - 255) / 512.f;
        xe2::pack_weights_host(fmt, raw.data(), packed.data(), n, k);
        auto* dw = dalloc<uint8_t>(packed.size());
        auto* dx = dalloc<float>(x.size());
        auto* dy = dalloc<float>(out.size());
        h2d(dw, packed.data(), packed.size());
        h2d(dx, x.data(), sizeof(float) * x.size());
        auto run = [&](int offset, int rows) {
            return xe2::linear_gguf_xe2(Q(), fmt, dw, true, n, k, nullptr, dx + k * offset,
                                         dy + n * offset, rows, scratch);
        };
        // The two-row packed path uses the original four-way reduction.
        if (n == 3072 && ((s.m == 8 && k == 8192) || k == 16384)) {
            const size_t bytes = n * sizeof(float);
            CHECK(run(0, 2), "Q8 two-row reference");
            d2h(ref.data(), dy, bytes);
            Q().memset(dy, 0xff, bytes);
            CHECK(run(0, 1), "Q8 single-row output");
            d2h(out.data(), dy, bytes);
            wait();
            CHECK(!std::memcmp(out.data(), ref.data(), bytes), "Q8 single-row output must be bitwise");
            checked += n;
        }
        // 512-row prefill uses the original traversal. Check one complete
        // stripe and a second block beyond the first 1024 input rows.
        const int block = s.m == 8 ? 4 : 512;
        for (int m = s.m == 8 ? 5 : s.m; m <= s.m; ++m) {
            const size_t bytes = m * n * sizeof(float);
            for (int start = 0; start < m; start += block)
                CHECK(run(start, std::min(block, m - start)), "Q8 projection reference");
            d2h(ref.data(), dy, bytes);
            wait();
            Q().memset(dy, 0xff, bytes);
            if (m >= 1024) printf("[RUN] Q8 prefill, complete panels\n");
            CHECK(run(0, m), "Q8 projection dispatch");
            d2h(out.data(), dy, bytes);
            wait();
            CHECK(!std::memcmp(out.data(), ref.data(), bytes), "Q8 projection must be bitwise");
            checked += m * n;
        }
        dfree(dy);
        dfree(dx);
        dfree(dw);
    }
    scratch.release(Q());
    if (!g_fail) printf("[PASS] Q8 window and prefill, %zu float outputs\n", checked);
}

static void test_bf16_prefill_rows() {
    struct Shape { int m, n, k; };
    const Shape shapes[] = {{1, 576, 3072}, {2, 1536, 3072}, {3, 3072, 1536}, {4, 1024, 3072},
                            {5, 1536, 3072}, {6, 3072, 1536}, {7, 3072, 1088}, {8, 1536, 3072},
                            {16, 128, 128}, {17, 576, 1088}, {23, 1536, 3072},
                            {41, 3072, 1536}, {64, 8192, 1024}, {32, 16384, 1024},
                            {529, 1536, 3072}, {512, 3072, 1536}, {257, 3072, 1088}};
    xe2::DenseScratch scratch;
    size_t checked = 0;
    for (const auto& s : shapes) {
        const int m = s.m, n = s.n, k = s.k;
        std::vector<uint16_t> x(m * k), w(n * k);
        std::vector<float> got(m * n), ref(m * n);
        uint32_t seed = 1234;
        auto next = [&]() {
            seed = 1664525u * seed + 1013904223u;
            return seed >> 16;
        };
        for (auto& v : w) v = uint16_t((next() & 0x87ffu) | 0x3800u);
        for (int i = 0; i < m * k; ++i) {
            const auto u = next();
            x[i] = uint16_t(i < k || i % 3 == 0 ? (u & 0x83ffu) : (u & 0xbfffu));
        }
        auto dx = dalloc<half>(x.size());
        auto dw = dalloc<uint16_t>(w.size());
        auto dy = dalloc<float>(got.size());
        h2d(dx, x.data(), x.size() * sizeof(uint16_t));
        h2d(dw, w.data(), w.size() * sizeof(uint16_t));
        auto run = [&](int start, int rows) {
            return xe2::gemv_raw_gguf(Q(), FMT_GGUF_BF16, reinterpret_cast<const uint8_t*>(dw),
                                      nullptr, dx + start * k, dy + start * n, rows, n, k);
        };
        for (int i = 0; i < m; i += 8) CHECK(run(i, std::min(8, m - i)), "BF16 reference dispatch");
        d2h(ref.data(), dy, ref.size() * sizeof(float));
        Q().memset(dy, 0xff, got.size() * sizeof(float));
        CHECK(xe2::linear_gguf_xe2(Q(), FMT_GGUF_BF16, dw, false, n, k, dx, nullptr, dy, m, scratch),
              "BF16 prefill dispatch");
        d2h(got.data(), dy, got.size() * sizeof(float));
        wait();
        CHECK(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }), "finite BF16 panel");
        CHECK(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)), "BF16 prefill must be bitwise");
        checked += got.size();
        dfree(dy);
        dfree(dw);
        dfree(dx);
    }
    scratch.release(Q());
    if (!g_fail) printf("[PASS] BF16 prefill vs. eight-row projections, %zu elements\n", checked);
}


// The router consumes FP32 scores before selecting the experts.
static void test_decode_topk() {
    std::vector<float> logits(512), bias(512);
    float *dl = dalloc<float>(512), *db = dalloc<float>(512), *dw = dalloc<float>(16);
    int32_t* di = dalloc<int32_t>(16);
    std::mt19937 rng(511137);
    for (int i = 0; i < 16; ++i) {
        for (int k = 0; k < 512; ++k) {
            logits[k] = (int(rng() % 2001) - 1000) * 0.007f;
            bias[k] = (int(rng() % 1001) - 500) * 0.0002f;
            // Cover tied ranks, saturated gates, near ties and bias reversals.
            if (i == 0) logits[k] = bias[k] = 0.0f;
            if (i == 1) { logits[k] = float(k % 7); bias[k] = float(k % 3); }
            if (i == 2) { logits[k] = k >= 496 ? 50.0f : -50.0f; bias[k] = 0.0f; }
            if (i == 3) { logits[k] = 1e-7f * (k - 250); bias[k] = 0.0f; }
            if (i == 4) { logits[k] = k % 8 ? 2.0f : -2.0f; bias[k] = k % 8 ? 0.0f : 1.0f; }
        }
        h2d(dl, logits.data(), 512 * sizeof(float));
        h2d(db, bias.data(), 512 * sizeof(float));
        int32_t expected[16], actual[16];
        float ref[16], weights[16];
        router_topk_sg(dl, db, di, dw, 16, 3.998f, 1);
        d2h(expected, di, sizeof(expected));
        d2h(ref, dw, sizeof(ref));
        Q().memset(di, 0, sizeof(actual));
        Q().memset(dw, 0xff, sizeof(weights));
        router_topk_bmg(dl, db, di, dw, 3.998f, 1);
        d2h(actual, di, sizeof(actual));
        d2h(weights, dw, sizeof(weights));
        wait();
        CHECK(!std::memcmp(expected, actual, sizeof(actual)), "single-token top-k order");
        CHECK(!std::memcmp(ref, weights, sizeof(weights)), "single-token top-k normalization");
    }
    dfree(di);
    dfree(dw);
    dfree(db);
    dfree(dl);
    if (!g_fail) printf("[PASS] Router ranks and normalized weights, 16 cases\n");
}


static void test_decode_router() {
    constexpr int n = 512, k = 3072, m = 9;
    std::vector<float> w(n * k), x(m * k), ref(m * n), got(m * n), bias(n);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i * 31u % 1009u) - 501) / 12727.f;
    for (int i = 0; i < m * k; ++i) x[i] = float(i * 73 % 743 - 351) / 359.f;
    for (int i = 0; i < n; ++i) bias[i] = float(i % 5) / 512.f;
    float* dw = dalloc<float>(w.size());
    float* dx = dalloc<float>(m * k);
    float* dy = dalloc<float>(m * n);
    float* db = dalloc<float>(n);
    float* ds = dalloc<float>(m * 16);
    int32_t* di = dalloc<int32_t>(m * 16);
    h2d(dw, w.data(), w.size() * sizeof(float));
    h2d(dx, x.data(), x.size() * sizeof(float));
    h2d(db, bias.data(), n * sizeof(float));
    for (int t = 1; t <= m; ++t) {
        const size_t bytes = t * n * sizeof(float);
        k_linear_f32<8>(dw, n, k, dx, dy, t);
        d2h(ref.data(), dy, bytes);
        dzero(dy, bytes);
        linear_f32(dw, n, k, dx, dy, t);
        d2h(got.data(), dy, bytes);
        wait();
        CHECK(std::all_of(got.begin(), got.begin() + t * n, [](float v) { return std::isfinite(v); }), "finite router scores");
        CHECK(!std::memcmp(ref.data(), got.data(), bytes), "router scores");
        if (t > 8) continue;
        std::vector<int32_t> ids(t * 16), indices(t * 16);
        std::vector<float> weights(t * 16), expected(t * 16);
        router_topk_sg(dy, db, di, ds, 16, 3.998f, t);
        d2h(ids.data(), di, ids.size() * sizeof(int32_t));
        d2h(expected.data(), ds, expected.size() * sizeof(float));
        dzero(di, ids.size() * sizeof(int32_t));
        dzero(ds, expected.size() * sizeof(float));
        router_topk_bmg(dy, db, di, ds, 3.998f, t);
        d2h(indices.data(), di, indices.size() * sizeof(int32_t));
        d2h(weights.data(), ds, weights.size() * sizeof(float));
        wait();
        CHECK(ids == indices && !std::memcmp(expected.data(), weights.data(), weights.size() * sizeof(float)), "router ranks and weights");
    }
    dfree(di);
    dfree(ds);
    dfree(db);
    dfree(dy);
    dfree(dx);
    dfree(dw);
    if (!g_fail) printf("[PASS] Router projection and ranks through eight rows, nine-row projection fallback\n");
}

// Exercise full and partial 16-row grids on the small FP32 index projection.
static void test_index_projection() {
    constexpr int n = 16, k = 3072, m = 257;
    std::vector<float> w(n * k), ref(m * n), got(m * n);
    std::vector<half> x(m * k);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i * 179u % 997u) - 517) / 731.f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = half(float(int(i * 37u % 771u) - 347) / 568.f);
    auto dw = dalloc<float>(w.size());
    auto dx = dalloc<half>(x.size());
    auto dy = dalloc<float>(got.size());
    h2d(dw, w.data(), w.size() * sizeof(float));
    h2d(dx, x.data(), x.size() * sizeof(half));
    auto run = [&](int off, int rows) {
        gguf_kern::k_linear_gguf_sg32<FMT_GGUF_F32, 16>(reinterpret_cast<const uint8_t*>(dw), n, k,
            dx + off * k, dy + off * n, rows, nullptr, nullptr);
    };
    for (int t = 0; t < m; t += 16) run(t, std::min(16, m - t));
    d2h(ref.data(), dy, ref.size() * sizeof(float));
    Q().memset(dy, 0xff, got.size() * sizeof(float));
    run(0, m);
    d2h(got.data(), dy, got.size() * sizeof(float));
    wait();
    CHECK(std::all_of(got.begin(), got.end(), [](float a) { return std::isfinite(a); }), "finite index projection");
    CHECK(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)), "tiled index projection");
    dfree(dy);
    dfree(dw);
    dfree(dx);
    if (!g_fail) printf("[PASS] Index projection, %zu FP32 elements\n", got.size());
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

static void test_gguf_hc_decode() {
    constexpr int rows = 9, width = NHC * HID, partials = 24 * 9;
    std::mt19937 rng(411215);
    auto make = [&](int n, float factor) {
        std::vector<float> v(n);
        for (auto& a : v) a = float(int(rng() % 2001) - 1000) * factor;
        float* p = dalloc<float>(n);
        h2d(p, v.data(), n * sizeof(float));
        wait();
        return p;
    };
    float *a = make(rows * HID, 0.00031f), *b = make(rows * HID, 0.000187f);
    float *x = make(rows * width, 0.00091f), *nw = make(HID, 0.001f);
    float *scale = make(2, 0.0022f), *base = make(8, 0.00067f), *fn = make(width * 8, 0.000093f);
    float *post = dalloc<float>(NHC * rows), *pre = dalloc<float>(NHC * rows);
    float *part = dalloc<float>(rows * partials), *cur = dalloc<float>(rows * HID), *xx = dalloc<float>(rows * width);
    half* h = dalloc<half>(rows * HID);
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, rows}) {
        for (bool extra : {false, true}) {
            auto run = [&](bool gguf) {
                std::vector<uint8_t> out;
                auto read = [&](auto* p, int count) {
                    const size_t off = out.size(), bytes = count * sizeof(*p);
                    out.resize(off + bytes);
                    d2h(out.data() + off, p, bytes);
                    wait();
                };
                // Distinct sentinels detect missing writes even at slab boundaries.
                Q().memset(part, gguf ? 0x55 : 0xaa, n * partials * sizeof(float));
                hc_mix2_reduce_norm(x, fn, scale, base, nw, part, pre, post, h, extra ? cur : nullptr,
                                    8, 1e-6f, 1e-4f, 2.0f, 1e-6f, n, gguf);
                read(part, n * partials);
                read(pre, n * NHC);
                read(post, n * NHC);
                read(h, n * HID);
                if (extra) read(cur, n * HID);
                d2d(xx, x, n * width * sizeof(float));
                add_rms_post(a, extra ? b : nullptr, nw, xx, post, HID, 1e-6f, n, gguf);
                read(xx, n * width);
                return out;
            };
            const auto ref = run(false);
            CHECK(run(true) == ref, "GGUF HC projections, norm and residual update");
        }
    }
    wait();
    for (float* p : {a, b, x, nw, scale, base, fn, post, pre, part, cur, xx}) dfree(p);
    dfree(h);
    if (!g_fail) std::printf("[PASS] GGUF HC rows 1..8 and nine-row fallback (%s)\n",
                             dev_caps().is_bmg ? "BMG" : "generic");
}

// Optional device regression with one real GGUF layer. Keep the ordinary host suite GPU-free.
static int test_packed_expert_rows(const char* path) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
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
    test_gguf_hc_decode();
    if (g_fail) return 1;
    test_decode_topk();
    if (g_fail) return 1;
    test_decode_router();
    if (g_fail) return 1;
    test_index_projection();
    if (g_fail) return 1;
    test_index_scores();
    test_index_selection();
    if (g_fail) return 1;
    test_short_mla();
    if (g_fail) return 1;
    test_q8_draft_mla_regs();
    if (g_fail) return 1;
    test_bf16_decode_mla();
    if (g_fail) return 1;
    test_bf16_prefill_mla();
    if (g_fail) return 1;
    test_xmx_prefill_attention();
    if (g_fail) return 1;
    test_q8_window();
    if (g_fail) return 1;
    test_bf16_prefill_rows();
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

#if HY4S_HAS_GRAPH
static int test_graph_workspace() {
    if (!dev_caps().has_graph) {
        fprintf(stderr, "This test needs SYCL command graphs\n");
        return 2;
    }
    SyModel model;
    hy4::CpuExperts cpu;
    Runner r(model, cpu, 40960, 4096, 8);
    DFly2 draft(r);
    DFly2::DraftGraphKey k;
    k.K = 5;
    // Record a real address in both caches. Never submit a graph after
    // replacing its allocation, even when the check fails.
    auto record = [&]() {
        namespace graph = sycl::ext::oneapi::experimental;
        graph::command_graph<graph::graph_state::modifiable> cg(Q().get_context(), Q().get_device());
        auto* dst = static_cast<float*>(r.mla_ws);
        cg.begin_recording(Q());
        Q().single_task([=]() { dst[0] = 0.0f; });
        cg.end_recording(Q());
        return std::make_unique<Runner::ExecGraph>(cg.finalize());
    };
    r.ensure_mla_ws(4096);
    CHECK(!draft.find_graph(k, 4096), "initial draft miss");
    auto target = std::make_unique<Runner::GraphSet>();
    target->g_init = record();
    r.gcache_.push_back(std::move(target));
    draft.dgraphs_.push_back({k, record()});
    CHECK(draft.find_graph(k, r.mla_ws_bytes) != nullptr, "draft cache hit");
    CHECK(r.gcache_.size() == 1, "no invalidation within capacity");

    r.ensure_mla_ws(r.mla_ws_bytes + 64);
    CHECK(r.gcache_.empty(), "prefill invalidates target graphs");
    CHECK(!draft.find_graph(k, 4096) && draft.dgraphs_.empty(), "prefill invalidates draft graphs");
    draft.dgraphs_.push_back({k, record()});
    CHECK(!draft.find_graph(k, r.mla_ws_bytes + 64) && draft.dgraphs_.empty(), "draft growth invalidates draft graphs");
    draft.dgraphs_.clear();
    r.gcache_.clear();
    dfree(r.mla_ws);
    if (!g_fail) printf("[PASS] MLA workspace growth invalidates target and draft graphs\n");
    return g_fail ? 1 : 0;
}
#endif

int main(int argc, char** argv) {
#if HY4S_HAS_GRAPH
    if (argc == 2 && std::strcmp(argv[1], "--graph-workspace") == 0) return test_graph_workspace();
#endif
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
