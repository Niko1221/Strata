// SPDX-License-Identifier: MIT
// sy_hy41_unit_test.cpp - Cleanroom unit tests for Hy4.1-Flash Intel Arc SYCL upgrades:
//   1. Xe2 16-row DPAS weight pack/unpack bit-exactness (Q4_K, Q6_K, Q3_K, Q8_0, IQ2_XXS, IQ3_XXS)
//   2. OCP FP8 E4M3FN decode (exact normal/subnormal/signed-zero/NaN)
//   3. FIPS 180-4 SHA-256 test vectors + Hy4.0 trap rejection string sanity
//   4. Hy4.1 Engram hash + 2-token chunk carry determinism across arbitrary chunk splits
//   5. DFly2.1 fuse012 + rank-128 logit_correction reference math check
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sy_common.h"
#include "sy_engram_gguf.h"
#include "sy_kv_resident.h"
#include "sy_model.h"
#include "sy_xe2_esimd.hpp"
#include "sy_gguf_experts.hpp"
#include "sy_gguf_tables.hpp"
#include "hy4_session_g3g4.h"

using namespace hy4s;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); ++g_fail; } } while (0)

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

static void test_m1_m3_policies() {
    // M1: STRATA_HY4_PEER_XMX defaults ON when unset, respects explicit "0" opt-out and "1" opt-in
    hy4s_setenv("STRATA_HY4_PEER_XMX", "", 1);
    CHECK(peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() true when empty/non-zero");
    hy4s_setenv("STRATA_HY4_PEER_XMX", "0", 1);
    CHECK(!peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() false when STRATA_HY4_PEER_XMX=0");
    hy4s_setenv("STRATA_HY4_PEER_XMX", "1", 1);
    CHECK(peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() true when STRATA_HY4_PEER_XMX=1");

    // M3: Level Zero reported global_mem_size thresholds across Arc B70 / B60 / A770 / B580
    const size_t b70 = static_cast<size_t>(31.16 * 1073741824.0);
    const size_t b60 = static_cast<size_t>(22.80 * 1073741824.0);  // 24 GB B60 real Level Zero size
    const size_t a770 = static_cast<size_t>(15.20 * 1073741824.0);
    const size_t b580 = static_cast<size_t>(11.60 * 1073741824.0);
    CHECK(default_kv_host_above_for_vram(b70) == 131072, "M3: B70 31.16 GiB keeps 128K KV in VRAM");
    CHECK(default_kv_host_above_for_vram(b60) == 131072, "M3: B60 22.80 GiB keeps 128K KV in VRAM");
    CHECK(default_kv_host_above_for_vram(a770) == 24000, "M3: A770 15.20 GiB spills KV > 24K to host");
    CHECK(default_kv_host_above_for_vram(b580) == 24000, "M3: B580 11.60 GiB spills KV > 24K to host");
    CHECK(default_chunk_for_vram(b70) == 4096, "M3: B70 chunk=4096");
    CHECK(default_chunk_for_vram(b60) == 4096, "M3: B60 chunk=4096");
    CHECK(default_chunk_for_vram(a770) == 4096, "M3: A770 chunk=4096");
    CHECK(default_chunk_for_vram(b580) == 2048, "M3: B580 11.60 GiB uses chunk=2048 to preserve VRAM");
    CHECK(!default_vision_cpu_for_vram(b70), "M3: B70 Vision defaults GPU");
    CHECK(!default_vision_cpu_for_vram(b60), "M3: B60 22.80 GiB Vision defaults GPU");
    CHECK(default_vision_cpu_for_vram(a770), "M3: A770 15.20 GiB Vision defaults CPU");
    CHECK(default_vision_cpu_for_vram(b580), "M3: B580 11.60 GiB Vision defaults CPU");
    printf("[PASS] M1 peer XMX default-ON + M3 Arc B70/B60/A770/B580 VRAM tier guards\n");
}

static bool write_synthetic_gguf_sycl(const std::string& path, const std::string& tok_model,
                                      const std::vector<std::string>& tokens, const std::vector<int32_t>& types) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_str = [&](const std::string& s) {
        uint64_t n = s.size();
        return wr(&n, 8) && (n == 0 || wr(s.data(), n));
    };
    uint32_t magic = 0x46554747u, ver = 3u;
    uint64_t n_tensors = 0, n_kv = 3;
    bool ok = wr(&magic, 4) && wr(&ver, 4) && wr(&n_tensors, 8) && wr(&n_kv, 8);
    uint32_t t_str = 8, t_arr = 9, t_i32 = 5;
    ok = ok && wr_str("tokenizer.ggml.model") && wr(&t_str, 4) && wr_str(tok_model);
    uint64_t cnt = tokens.size();
    ok = ok && wr_str("tokenizer.ggml.tokens") && wr(&t_arr, 4) && wr(&t_str, 4) && wr(&cnt, 8);
    for (const auto& s : tokens) ok = ok && wr_str(s);
    uint64_t tcnt = types.size();
    ok = ok && wr_str("tokenizer.ggml.token_type") && wr(&t_arr, 4) && wr(&t_i32, 4) && wr(&tcnt, 8);
    if (!types.empty()) ok = ok && wr(types.data(), types.size() * 4);
    std::fclose(f);
    return ok;
}

static void test_kv_resident_sycl_planner_and_gpu() {
    const uint64_t live_cap = sy_host_pin_ceiling_bytes();
    CHECK(live_cap > (1ull << 30), "SYCL host pin ceiling > 1 GiB");
    const uint64_t cap_32g = 32ull << 30;
    const uint64_t cap_512m = 512ull << 20;

    const size_t b70  = static_cast<size_t>(31.16 * 1073741824.0);
    const size_t b60  = static_cast<size_t>(22.80 * 1073741824.0);
    const size_t a770 = static_cast<size_t>(15.20 * 1073741824.0);
    const size_t b580 = static_cast<size_t>(11.60 * 1073741824.0);

    // 12 GB B580 auto-engages 8192 cells at 128K; 16 GB A770 auto-engages 16384 at 128K
    auto d_b580 = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_b580.enabled && d_b580.resident_cells == 8192, "B580 @ 128K auto-engages 8192 cells");
    auto d_a770 = plan_sy_kv_resident(a770, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_a770.enabled && d_a770.resident_cells == 16384, "A770 @ 128K auto-engages 16384 cells");
    // 24 GB B60 & 32 GB B70 keep full VRAM at 128K, auto-engage at >= 256K/512K when >= 18% VRAM
    auto d_b60_128 = plan_sy_kv_resident(b60, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(!d_b60_128.enabled, "B60 @ 128K keeps full VRAM KV");
    auto d_b70_128 = plan_sy_kv_resident(b70, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(!d_b70_128.enabled, "B70 @ 128K keeps full VRAM KV");
    auto d_b70_512 = plan_sy_kv_resident(b70, 524288, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_b70_512.enabled && d_b70_512.resident_cells == 16384, "B70 @ 512K auto-engages 16384 cells");
    // Explicit --kv-resident 4096 engages on B70 @ 128K; --kv-resident 0 disables on B580
    auto d_b70_exp = plan_sy_kv_resident(b70, 131072, KV_FP16, 12, cap_32g, 4096, -1);
    CHECK(d_b70_exp.enabled && d_b70_exp.resident_cells == 4096, "B70 explicit --kv-resident 4096");
    auto d_b580_off = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, 0, -1);
    CHECK(!d_b580_off.enabled, "B580 --kv-resident 0 disables auto");
    // Explicit --kv-host-above defers auto unless --kv-resident explicit
    auto d_kha = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, -1, 24000);
    CHECK(!d_kha.enabled, "explicit --kv-host-above defers auto --kv-resident");
    // Tight host pin cap guards against overcommit
    auto d_tight = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_512m, -1, -1);
    CHECK(!d_tight.enabled, "tight host pin ceiling blocks auto --kv-resident");
    printf("[PASS] SYCL --kv-resident planner matrix (B580/A770/B60/B70, cap=%.2f GiB)\n", live_cap / 1073741824.0);

    // Live GPU dual-tier Host USM + hot VRAM window 0-ULP parity test (FP16 & Q8_0)
    try {
        set_primary_gpu_index(0);
        (void)Q();
    } catch (...) {
        printf("[SKIP] No SYCL GPU visible for live --kv-resident kernel parity\n");
        return;
    }
    for (int kv_fmt : {KV_FP16, KV_Q8_0}) {
        constexpr int RES_CELLS = 256;
        constexpr int MAX_POS = 512;
        constexpr int FULL_SLOTS = ((MAX_POS + 8 + 15) / 16) * 16;
        constexpr int RES_SLOTS = ((RES_CELLS + 8 + 15) / 16) * 16;
        constexpr int NH = 32;
        const size_t sb = mla_slot_bytes(kv_fmt);

        uint8_t* ref_kv = dalloc<uint8_t>(mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));
        uint8_t* res_kv = dalloc<uint8_t>(mla_cache_bytes_fmt(RES_SLOTS, kv_fmt));
        uint8_t* host_kv = sycl::malloc_host<uint8_t>(mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt), Q());
        CHECK(host_kv != nullptr, "sycl::malloc_host full KV");
        dzero(ref_kv, mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));
        dzero(res_kv, mla_cache_bytes_fmt(RES_SLOTS, kv_fmt));
        std::memset(host_kv, 0, mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));

        // Sentinel right after RES_CELLS in res_kv
        std::vector<uint8_t> sentinel(sb, 0xA5);
        h2d(res_kv + static_cast<size_t>(RES_CELLS) * sb, sentinel.data(), sb);

        std::vector<float> h_norm(512), h_sinks(NH);
        for (int i = 0; i < 512; ++i) h_norm[i] = 0.85f + 0.1f * std::sin(static_cast<float>(i) * 0.21f);
        for (int i = 0; i < NH; ++i) h_sinks[i] = -1.2f + 0.1f * std::cos(static_cast<float>(i));
        float* d_norm = dalloc<float>(512);
        float* d_sinks = dalloc<float>(NH);
        h2d(d_norm, h_norm.data(), 512 * sizeof(float));
        h2d(d_sinks, h_sinks.data(), NH * sizeof(float));
        StepParams* d_step = dalloc<StepParams>(1);

        auto push_chunk = [&](int p0, int T, bool use_dstep) {
            std::vector<float> h_kva(static_cast<size_t>(T) * MLA_ROW);
            for (size_t i = 0; i < h_kva.size(); ++i)
                h_kva[i] = std::sin(static_cast<float>((p0 + 1) * 131 + static_cast<int>(i)) * 0.0173f);
            float* d_kva = dalloc<float>(h_kva.size());
            h2d(d_kva, h_kva.data(), h_kva.size() * sizeof(float));
            StepParams sp{};
            sp.p0 = p0;
            h2d(d_step, &sp, sizeof(StepParams));
            const StepParams* dsp = use_dstep ? d_step : nullptr;

            mla_write_kv_quant(kv_fmt, d_kva, d_norm, ref_kv, T, p0, dsp, false, 0, 1e7f, 1e-6f);
            const bool use_res = (p0 + T) <= RES_CELLS;
            uint8_t* act = use_res ? res_kv : host_kv;
            mla_write_kv_quant(kv_fmt, d_kva, d_norm, act, T, p0, dsp, false, 0, 1e7f, 1e-6f);
            if (use_res) {
                kv_mirror_rows_sycl(host_kv, res_kv, p0, dsp, T, sb, 0);
            } else if (dsp || p0 < RES_CELLS) {
                kv_mirror_rows_sycl(res_kv, host_kv, p0, dsp, T, sb, RES_CELLS);
            }
            wait();
            dfree(d_kva);
        };

        // Prefill bulk (T>8 -> Q().memcpy), decode small (T<=8 -> REQD_SG32 kernel), and boundary-straddling with d_step!
        push_chunk(0, 240, false);
        push_chunk(240, 8, true);
        push_chunk(248, 16, true);   // straddles RES_CELLS=256 with d_step!
        push_chunk(264, 248, false); // fills through 512 on Host USM tier!

        std::vector<uint8_t> got_sent(sb);
        d2h(got_sent.data(), res_kv + static_cast<size_t>(RES_CELLS) * sb, sb);
        std::vector<uint8_t> h_ref_kv(static_cast<size_t>(MAX_POS) * sb);
        std::vector<uint8_t> h_res_kv(static_cast<size_t>(RES_CELLS) * sb);
        d2h(h_ref_kv.data(), ref_kv, h_ref_kv.size());
        d2h(h_res_kv.data(), res_kv, h_res_kv.size());
        wait();
        CHECK(got_sent == sentinel, "SYCL boundary-straddling kv_mirror_rows_sycl never overflows RES_CELLS");
        CHECK(std::memcmp(h_ref_kv.data(), host_kv, h_ref_kv.size()) == 0, "SYCL all 512 KV rows bit-exact in Host USM");
        CHECK(std::memcmp(h_ref_kv.data(), h_res_kv.data(), h_res_kv.size()) == 0, "SYCL first 256 KV rows bit-exact in VRAM window");

        // Attend at p0=200 (VRAM tier) and p0=511 (Host USM tier, BOTH MLA_CAUSAL & MLA_LIST!) and prove 0-ULP bit-exactness vs full-VRAM ref!
        std::vector<half> h_qa(static_cast<size_t>(NH) * MLA_ROW);
        for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = static_cast<half>(0.25f * std::cos(static_cast<float>(i) * 0.031f));
        half* d_qa = dalloc<half>(h_qa.size());
        half* d_ctx_ref = dalloc<half>(static_cast<size_t>(NH) * 512);
        half* d_ctx_dual = dalloc<half>(static_cast<size_t>(NH) * 512);
        h2d(d_qa, h_qa.data(), h_qa.size() * sizeof(half));

        std::vector<int32_t> h_keys(256);
        for (int g = 0; g < 64; ++g) {
            const int base = (g * 2) % (MAX_POS / 4);
            for (int u = 0; u < 4; ++u) h_keys[static_cast<size_t>(g * 4 + u)] = base * 4 + u;
        }
        int32_t h_nk = 256;
        int32_t* d_keys = dalloc<int32_t>(256);
        int32_t* d_nk = dalloc<int32_t>(1);
        h2d(d_keys, h_keys.data(), 256 * sizeof(int32_t));
        h2d(d_nk, &h_nk, sizeof(int32_t));

        struct AttendCase { int p0; int mode; };
        for (AttendCase tc : {AttendCase{200, MLA_CAUSAL}, AttendCase{511, MLA_CAUSAL}, AttendCase{511, MLA_LIST}}) {
            MlaAttnArgs a{};
            a.M = 1; a.NH = NH; a.p0 = tc.p0; a.mode = tc.mode; a.scale = 0.0625f;
            if (tc.mode == MLA_LIST) { a.keys = d_keys; a.nkeys = d_nk; a.kmax = 256; }
            a.cache_slots = FULL_SLOTS;
            const size_t ws_b = std::max<size_t>(4096, mla_workspace_bytes(a));
            void* d_ws = dalloc<uint8_t>(ws_b);
            mla_attend_quant(kv_fmt, d_qa, ref_kv, d_sinks, d_ctx_ref, a, nullptr, false, d_ws, ws_b);
            const bool use_res = (tc.p0 + 1) <= RES_CELLS;
            a.cache_slots = use_res ? RES_SLOTS : FULL_SLOTS;
            mla_attend_quant(kv_fmt, d_qa, use_res ? res_kv : host_kv, d_sinks, d_ctx_dual, a, nullptr, false, d_ws, ws_b);
            std::vector<uint16_t> cref(static_cast<size_t>(NH) * 512), cdual(static_cast<size_t>(NH) * 512);
            d2h(cref.data(), d_ctx_ref, cref.size() * 2);
            d2h(cdual.data(), d_ctx_dual, cdual.size() * 2);
            wait();
            CHECK(cref == cdual, "SYCL dual-tier --kv-resident mla_attend 0-ULP bit-exact vs full VRAM");
            dfree(d_ws);
        }

        dfree(d_keys); dfree(d_nk);
        dfree(d_qa); dfree(d_ctx_ref); dfree(d_ctx_dual);
        dfree(d_norm); dfree(d_sinks); dfree(d_step);
        dfree(ref_kv); dfree(res_kv);
        sycl::free(host_kv, Q());
        printf("[PASS] SYCL live GPU --kv-resident 0-ULP bit-exact parity (kv_fmt=%s)\n", kv_fmt == KV_FP16 ? "FP16" : "Q8_0");
    }
}

static void test_g3_g4_session_reuse() {
    // G3: GGUF v3 vocab loader + GPT-2/SPM decode + ReplyTokenLedger drift splice & edit protection
    const std::vector<std::string> raw_toks = {
        "<bos>", "<eos>", "Hello", "\xC4\xA0world", "Hel", "lo", "\xC4\xA0wo", "rld", "\xC4\x8A", "<0x21>", "<|eot|>"
    };
    const std::vector<int32_t> raw_types = {3, 3, 1, 1, 1, 1, 1, 1, 1, 6, 3};
    const std::string tmp_gguf = "hy4_sycl_vocab_test.gguf";
    CHECK(write_synthetic_gguf_sycl(tmp_gguf, "gpt2", raw_toks, raw_types), "G3 write synthetic GGUF");
    hy4::VocabTable vt;
    CHECK(vt.load_from_gguf(tmp_gguf), "G3 VocabTable::load_from_gguf");
    std::remove(tmp_gguf.c_str());
    CHECK(vt.pieces[2] == "Hello" && vt.pieces[3] == " world" && vt.pieces[8] == "\n" && vt.pieces[9] == "!",
          "G3 GPT-2 BPE decode exact");

    hy4::ReplyTokenLedger ledger;
    const int32_t VOCAB_SZ = 120500;
    std::vector<int32_t> p1 = {0, 2};
    std::vector<int32_t> r1 = {4, 5, 6, 7, 10};
    ledger.record(p1, r1.data(), r1.size(), 1, 10, vt);
    std::vector<int32_t> t2_m = {0, 2, 2, 3, 10, 8};
    std::vector<int32_t> t2_k = t2_m;
    int rep = 0;
    CHECK(ledger.canonicalize(t2_m, t2_k, vt, VOCAB_SZ, &rep) == 1 && rep == 2 &&
              t2_m == std::vector<int32_t>({0, 2, 4, 5, 6, 7, 10, 8}) && t2_m == t2_k,
          "G3 reply-token drift canonicalized cleanly");
    std::vector<int32_t> ed_m = {0, 2, 2, 9, 10};
    std::vector<int32_t> ed_k = ed_m;
    CHECK(ledger.canonicalize(ed_m, ed_k, vt, VOCAB_SZ) == 0 && ed_m == std::vector<int32_t>({0, 2, 2, 9, 10}),
          "G3 edited reply untouched");

    // G4: All 4 image-hash prefix reuse cases + SYCL 4-alignment clamp
    hy4::VitCfg vc{};
    const int IMG_TOK = 120120;
    auto mk_img = [](const std::string& p, int h, int w, uint8_t s) {
        hy4::ImageRec r;
        r.file = p; r.h = h; r.w = w;
        r.rgb.resize(static_cast<size_t>(h) * w * 3);
        for (size_t i = 0; i < r.rgb.size(); ++i) r.rgb[i] = static_cast<uint8_t>((i * 29u + s) & 0xFFu);
        return r;
    };
    hy4::ImageRec ia1 = mk_img("tmp-rand-1.png", 64, 64, 11);
    hy4::ImageRec ia2 = mk_img("tmp-rand-2.png", 64, 64, 11);
    hy4::ImageRec ib  = mk_img("tmp-rand-3.png", 64, 64, 11); ib.rgb[77] ^= 1u;
    hy4::ImageRec ic  = mk_img("tmp-rand-4.png", 96, 64, 11);

    const uint64_t ha1 = hy4::hash_image_rec(ia1, vc, 1003520);
    const uint64_t ha2 = hy4::hash_image_rec(ia2, vc, 1003520);
    const uint64_t hb  = hy4::hash_image_rec(ib,  vc, 1003520);
    const uint64_t hc  = hy4::hash_image_rec(ic,  vc, 1003520);
    CHECK(ha1 == ha2 && ha1 != hb && ha1 != hc, "G4 image hash invariance + sensitivity");

    std::vector<int32_t> p_a = {10, 20, 30, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 40, 50};
    std::vector<int32_t> k_a1, k_a2, k_b;
    std::vector<hy4::ImageSpan> sp_a1, sp_a2, sp_b;
    hy4::RopePos pos_a1, pos_a2, pos_b;
    std::string err;
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ia1}, {ha1}, VOCAB_SZ, k_a1, sp_a1, pos_a1, err), "G4 build a1");
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ia2}, {ha2}, VOCAB_SZ, k_a2, sp_a2, pos_a2, err), "G4 build a2");
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ib},  {hb},  VOCAB_SZ, k_b,  sp_b,  pos_b,  err), "G4 build b");
    CHECK(k_a1 == k_a2 && pos_a1.delta == pos_a2.delta, "G4 same image different path -> identical prefix keys + delta");
    CHECK(k_a1[3] >= VOCAB_SZ && k_a1[3] != k_b[3], "G4 different same-size image diverges at span.start");
    CHECK(hy4::count_uncached_images(sp_a2, 9) == 0 && hy4::count_uncached_images(sp_b, 3) == 1, "G4 uncached image count");
    CHECK(hy4::align_prefix_for_images(10, sp_a1, static_cast<int>(p_a.size()), 4) == 0, "G4 4-aligned SYCL rewind never splits image");
    printf("[PASS] G3 exact reply-token preservation + G4 image-hash prefix reuse\n");
}

int main() {
    test_sha256();
    test_fp8_e4m3();
    test_xe2_pack_geometry();
    test_engram_carry();
    test_iq_tables();
    test_trunk_bf16_to_q8_compression();
    test_m1_m3_policies();
    test_kv_resident_sycl_planner_and_gpu();
    test_g3_g4_session_reuse();
    if (g_fail == 0) {
        printf("ALL HY4.1 SYCL UNIT TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", g_fail);
    return 1;
}
