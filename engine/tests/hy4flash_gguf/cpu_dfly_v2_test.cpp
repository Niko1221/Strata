// engine/tests/hy4flash_gguf/cpu_dfly_v2_test.cpp
// Exhaustive unit + 0-ULP bit-exact parity + microbench test suite for all 6 new
// Hy4.1-Flash CUDA/Host Rewrite #6 + A9 modules:
//   1. fused_gu_cpu.{hpp,cpp}    (Fused Gate+Up+Clamped-SwiGLU+Rule-E Q8_1, AVX2 2-row, VNNI 2x2/4-row, x86 IQ4_NL)
//   2. neon_iq2s_q2k.{hpp,cpp}   (ARM64 NEON IQ2_S/Q2_K/IQ3_S/Q5_K/IQ4_XS/IQ4_NL + fused NEON GU)
//   3. dfly_tree.hpp             (2-branch fork selector, 100% lossless greedy/stochastic verify, compaction, DFS, gate)
//   4. suffix_sam.hpp            (128K Incremental SAM, polynomial numeric draft, line-stripped/JSON/diff shadows)
//   5. cost_learner.hpp          (Per-context-bucket CostLearner, thermal split, persistence, CpuMoeMissPoolCalibrator)
//   6. cache_complement.hpp      (Cache-complement planner, 64 GB RAM + 96 GB VRAM safety floor, NUMA first-touch)

#include "cpu/fused_gu_cpu.hpp"
#include "cpu/neon_iq2s_q2k.hpp"
#include "strata/hy4flash_gguf/cache_complement.hpp"
#include "strata/hy4flash_gguf/cost_learner.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/dfly_tree.hpp"
#include "strata/hy4flash_gguf/suffix_sam.hpp"
#include "own/act_format.hpp"
#include "own/swiglu_math.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::cpu;
namespace rows = strata::hy4_flash::cpu::own_rows;
namespace fv2  = strata::hy4_flash::cpu::fused_v2;
namespace nv2  = strata::hy4_flash::cpu::neon_v2;
using own::ActBlock;

int g_failures = 0;

#define CHECK(cond, ...)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s -- ", __FILE__, __LINE__, #cond);              \
            std::fprintf(stderr, __VA_ARGS__);                                                    \
            std::fprintf(stderr, "\n");                                                           \
            ++g_failures;                                                                         \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

inline uint32_t fbits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline bool float_bit_eq(float a, float b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    return fbits(a) == fbits(b);
}

inline uint16_t float_to_half_simple(float f) noexcept {
    uint32_t x = fbits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Fill realistic quantized weight bytes (valid non-NaN fp16 scales so products are finite and non-trivial).
void fill_quant_weights(int type, std::vector<uint8_t>& buf, int n_rows, int64_t k, std::mt19937& rng) {
    const std::size_t rb = rows::row_bytes(type, k);
    buf.resize(static_cast<std::size_t>(n_rows) * rb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(-0.08f, 0.08f);
    for (auto& b : buf) b = static_cast<uint8_t>(byte_dist(rng));

    auto put_fp16 = [&](uint8_t* p, float v) {
        const uint16_t h = float_to_half_simple(v);
        p[0] = static_cast<uint8_t>(h & 0xFFu);
        p[1] = static_cast<uint8_t>(h >> 8);
    };

    const int be = rows::block_elems(type);
    const std::size_t bb = rows::block_bytes(type);
    const int nb = static_cast<int>(k / be);
    for (int r = 0; r < n_rows; ++r) {
        uint8_t* row = buf.data() + static_cast<std::size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<std::size_t>(b) * bb;
            switch (type) {
                case rows::kTypeQ2_K:
                    put_fp16(blk + 80, scale_dist(rng));
                    put_fp16(blk + 82, scale_dist(rng));
                    break;
                case rows::kTypeQ3_K:
                    put_fp16(blk + 108, scale_dist(rng));
                    break;
                case rows::kTypeQ4_K:
                case rows::kTypeQ5_K:
                    put_fp16(blk + 0, scale_dist(rng));
                    put_fp16(blk + 2, scale_dist(rng));
                    break;
                case rows::kTypeQ6_K:
                    put_fp16(blk + 208, scale_dist(rng));
                    break;
                case rows::kTypeQ8_0:
                case rows::kTypeIQ2_XXS:
                case rows::kTypeIQ2_XS:
                case rows::kTypeIQ2_S:
                case rows::kTypeIQ3_XXS:
                case rows::kTypeIQ3_S:
                case rows::kTypeIQ4_XS:
                case rows::kTypeIQ4_NL:
                    put_fp16(blk + 0, scale_dist(rng));
                    break;
                default:
                    break;
            }
        }
    }
}

void fill_activations(std::vector<ActBlock>& act, int64_t k, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.2f);
    std::vector<float> xf(static_cast<std::size_t>(k));
    for (float& v : xf) v = nd(rng);
    act.resize(static_cast<std::size_t>(k / 32));
    rows::scalar_kernels().quant(xf.data(), k, act.data());
}

const char* type_name(int type) {
    switch (type) {
        case rows::kTypeIQ2_XXS: return "IQ2_XXS";
        case rows::kTypeIQ2_S:   return "IQ2_S";
        case rows::kTypeQ2_K:    return "Q2_K";
        case rows::kTypeQ3_K:    return "Q3_K";
        case rows::kTypeIQ3_XXS: return "IQ3_XXS";
        case rows::kTypeIQ3_S:   return "IQ3_S";
        case rows::kTypeQ4_K:    return "Q4_K";
        case rows::kTypeQ5_K:    return "Q5_K";
        case rows::kTypeQ6_K:    return "Q6_K";
        case rows::kTypeIQ4_XS:  return "IQ4_XS";
        case rows::kTypeIQ4_NL:  return "IQ4_NL";
        case rows::kTypeQ8_0:    return "Q8_0";
        default:                 return "UNKNOWN";
    }
}

constexpr int kAll12Types[12] = {
    rows::kTypeIQ2_XXS, rows::kTypeIQ2_S, rows::kTypeQ2_K,   rows::kTypeQ3_K,
    rows::kTypeIQ3_XXS, rows::kTypeIQ3_S, rows::kTypeQ4_K,   rows::kTypeQ5_K,
    rows::kTypeQ6_K,    rows::kTypeIQ4_XS, rows::kTypeIQ4_NL, rows::kTypeQ8_0,
};

// =================================================================================================
// TEST 1: Fused CPU Gate+Up+SwiGLU+Q8_1 + AVX2 2-Row + VNNI 2x2/4-Row + x86 IQ4_NL (0-ULP Parity)
// =================================================================================================
bool test_fused_gu_cpu_parity() {
    std::printf("[Test 1] fused_gu_cpu 0-ULP bit-exact parity (all 12 formats, mixed GU, SwiGLU+Q8_1)...\n");
    fv2::reset_dispatch_stats();
    std::mt19937 rng(20261227u);

    // 1A. Vectorized SwiGLU + Rule-E Q8_1 tile32 0-ULP edge-case parity
    {
        alignas(32) float g[32], u[32];
        const float edge_g[16] = {
            -120.0f, -87.5f, -87.499f, -15.0f, -2.5f, -0.0f, 0.0f, 1e-35f,
            0.5f, 3.14159f, 7.0f, 12.0f, 88.69f, 88.7f, 120.0f, -1e-20f
        };
        std::uniform_real_distribution<float> ud(-14.0f, 14.0f);
        for (int i = 0; i < 16; ++i) { g[i] = edge_g[i]; u[i] = ud(rng); }
        for (int i = 16; i < 32; ++i) { g[i] = ud(rng); u[i] = ud(rng); }

        for (float clamp : {0.0f, 7.0f}) {
            ActBlock ref_q{}, simd_q{};
            float ref_h[32], simd_h[32];
            fv2::swiglu_quant_tile32(g, u, clamp, &ref_q, ref_h, static_cast<int>(rows::Tier::Scalar));
            fv2::swiglu_quant_tile32(g, u, clamp, &simd_q, simd_h, -1);
            for (int i = 0; i < 32; ++i) {
                CHECK(float_bit_eq(ref_h[i], simd_h[i]),
                      "swiglu float mismatch clamp=%.1f idx=%d: ref=%.9g (0x%08x) vs simd=%.9g (0x%08x)",
                      clamp, i, ref_h[i], fbits(ref_h[i]), simd_h[i], fbits(simd_h[i]));
            }
            CHECK(std::memcmp(&ref_q, &simd_q, sizeof(ActBlock)) == 0,
                  "swiglu ActBlock mismatch clamp=%.1f: ref(d=%.9g,s=%.9g) vs simd(d=%.9g,s=%.9g)",
                  clamp, ref_q.d, ref_q.s, simd_q.d, simd_q.s);
        }
        // Flushed all-zero tile (< 1e-30)
        float zg[32] = {}, zu[32] = {};
        for (int i = 0; i < 32; ++i) { zg[i] = 1e-35f; zu[i] = 1e-35f; }
        ActBlock ref_z{}, simd_z{};
        fv2::swiglu_quant_tile32(zg, zu, 7.0f, &ref_z, nullptr, static_cast<int>(rows::Tier::Scalar));
        fv2::swiglu_quant_tile32(zg, zu, 7.0f, &simd_z, nullptr, -1);
        CHECK(std::memcmp(&ref_z, &simd_z, sizeof(ActBlock)) == 0 && simd_z.d == 0.0f && simd_z.s == 0.0f,
              "flushed zero tile mismatch");
    }

    std::vector<rows::Tier> tiers_to_test;
    if (rows::available(rows::Tier::Avx2)) tiers_to_test.push_back(rows::Tier::Avx2);
    if (rows::available(rows::Tier::AvxVnni)) tiers_to_test.push_back(rows::Tier::AvxVnni);
    if (rows::available(rows::Tier::Vnni)) tiers_to_test.push_back(rows::Tier::Vnni);
#if defined(__x86_64__) || defined(_M_X64)
    CHECK(!tiers_to_test.empty(), "expected at least AVX2 on x86_64 host");
#else
    if (tiers_to_test.empty()) tiers_to_test.push_back(rows::Tier::Scalar);
#endif

    // 1B. All 12 formats: single-matrix dot_rows_v2 (nt = 1, 2, 5, odd rows, tail blocks) + fused GU + quant
    for (int tp : kAll12Types) {
        CHECK(fv2::has_fused_simd(tp), "has_fused_simd(%s) must be true", type_name(tp));
        const int64_t k = 1536;  // exact Hy4.1 dim/ff
        const int n_rows = 67;   // non-multiple of 4 and non-multiple of 32 to stress tails
        std::vector<uint8_t> w_gate, w_up, w_down;
        fill_quant_weights(tp, w_gate, n_rows, k, rng);
        fill_quant_weights(tp, w_up, n_rows, k, rng);
        const std::size_t rb = rows::row_bytes(tp, k);

        const int max_nt = 5;
        std::vector<std::vector<ActBlock>> acts(max_nt);
        const void* act_ptrs[max_nt];
        for (int t = 0; t < max_nt; ++t) {
            fill_activations(acts[t], k, rng);
            act_ptrs[t] = acts[t].data();
        }

        const rows::DotRowsFn scalar_fn = rows::scalar_kernels().for_type(tp);
        CHECK(scalar_fn != nullptr, "missing scalar ref for %s", type_name(tp));

        for (rows::Tier tier : tiers_to_test) {
            for (int nt : {1, 2, 5}) {
                // Single-matrix dot_rows_v2 on slice [3, 66)
                std::vector<std::vector<float>> ref(nt, std::vector<float>(n_rows, -123.0f));
                std::vector<std::vector<float>> got(nt, std::vector<float>(n_rows, -123.0f));
                float *rp[max_nt], *gp[max_nt];
                for (int t = 0; t < nt; ++t) { rp[t] = ref[t].data(); gp[t] = got[t].data(); }
                scalar_fn(w_gate.data(), rb, k, act_ptrs, nt, 3, 66, rp);
                fv2::dot_rows_v2(tp, w_gate.data(), rb, k, act_ptrs, nt, 3, 66, gp, static_cast<int>(tier));
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < n_rows; ++r) {
                        CHECK(float_bit_eq(ref[t][r], got[t][r]),
                              "dot_rows_v2 %s tier=%d nt=%d t=%d r=%d: ref=%.9g (0x%08x) vs got=%.9g (0x%08x)",
                              type_name(tp), static_cast<int>(tier), nt, t, r,
                              ref[t][r], fbits(ref[t][r]), got[t][r], fbits(got[t][r]));
                    }
                }

                // Fused GU + Clamped SwiGLU + Rule-E Q8_1 on [0, 64)
                const int ff_sub = 64;
                std::vector<std::vector<float>> ref_ff(nt, std::vector<float>(ff_sub, 0.0f));
                std::vector<std::vector<float>> got_ff(nt, std::vector<float>(ff_sub, 0.0f));
                std::vector<std::vector<ActBlock>> ref_hq(nt, std::vector<ActBlock>(ff_sub / 32));
                std::vector<std::vector<ActBlock>> got_hq(nt, std::vector<ActBlock>(ff_sub / 32));
                float *rffp[max_nt], *gffp[max_nt];
                void *rhqp[max_nt], *ghqp[max_nt];
                for (int t = 0; t < nt; ++t) {
                    rffp[t] = ref_ff[t].data(); gffp[t] = got_ff[t].data();
                    rhqp[t] = ref_hq[t].data(); ghqp[t] = got_hq[t].data();
                }
                fv2::fused_gu_swiglu_quant_rows(tp, w_gate.data(), rb, tp, w_up.data(), rb,
                                                k, 7.0f, act_ptrs, nt, 0, ff_sub, rhqp, rffp,
                                                static_cast<int>(rows::Tier::Scalar));
                fv2::fused_gu_swiglu_quant_rows(tp, w_gate.data(), rb, tp, w_up.data(), rb,
                                                k, 7.0f, act_ptrs, nt, 0, ff_sub, ghqp, gffp,
                                                static_cast<int>(tier));
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < ff_sub; ++r) {
                        CHECK(float_bit_eq(ref_ff[t][r], got_ff[t][r]),
                              "fused_gu %s tier=%d nt=%d t=%d r=%d mismatch",
                              type_name(tp), static_cast<int>(tier), nt, t, r);
                    }
                    CHECK(std::memcmp(ref_hq[t].data(), got_hq[t].data(), (ff_sub / 32) * sizeof(ActBlock)) == 0,
                          "fused_gu ActBlock %s tier=%d nt=%d t=%d mismatch",
                          type_name(tp), static_cast<int>(tier), nt, t);
                }
            }
        }
    }

    // 1C. Non-multiple-of-8 block tail tests for IQ4_NL and Q8_0 (k = 96, 160, 320) + large K=4352 (uncached ActPack)
    for (int tp : {rows::kTypeIQ4_NL, rows::kTypeQ8_0}) {
        for (int64_t k : {int64_t{96}, int64_t{160}, int64_t{320}, int64_t{4352}}) {
            const int n_rows = 11;
            std::vector<uint8_t> w;
            fill_quant_weights(tp, w, n_rows, k, rng);
            const std::size_t rb = rows::row_bytes(tp, k);
            std::vector<ActBlock> act;
            fill_activations(act, k, rng);
            const void* ap = act.data();
            std::vector<float> ref(n_rows), got(n_rows);
            float *rp = ref.data(), *gp = got.data();
            rows::scalar_kernels().for_type(tp)(w.data(), rb, k, &ap, 1, 0, n_rows, &rp);
            for (rows::Tier tier : tiers_to_test) {
                std::fill(got.begin(), got.end(), 0.0f);
                fv2::dot_rows_v2(tp, w.data(), rb, k, &ap, 1, 0, n_rows, &gp, static_cast<int>(tier));
                for (int r = 0; r < n_rows; ++r) {
                    CHECK(float_bit_eq(ref[r], got[r]),
                          "tail/large-K %s k=%lld tier=%d r=%d mismatch: ref=%.9g vs got=%.9g",
                          type_name(tp), static_cast<long long>(k), static_cast<int>(tier), r, ref[r], got[r]);
                }
            }
        }
    }

    // 1D. Direct iq4_nl_rows_avx2 / iq4_nl_rows_vnni / iq4_nl_rows_x86 + mixed gate_type != up_type + full fused_expert_eval
    {
        const int64_t dim = 512, ff = 256;
        const std::pair<int, int> mixed_pairs[] = {
            {rows::kTypeIQ2_XXS, rows::kTypeQ2_K},
            {rows::kTypeIQ2_S,   rows::kTypeQ3_K},
            {rows::kTypeQ4_K,    rows::kTypeIQ4_NL},
            {rows::kTypeQ5_K,    rows::kTypeQ6_K},
        };
        std::vector<ActBlock> act;
        fill_activations(act, dim, rng);
        const void* ap = act.data();
        for (const auto& mp : mixed_pairs) {
            std::vector<uint8_t> wg, wu, wd;
            fill_quant_weights(mp.first, wg, static_cast<int>(ff), dim, rng);
            fill_quant_weights(mp.second, wu, static_cast<int>(ff), dim, rng);
            fill_quant_weights(rows::kTypeIQ4_NL, wd, static_cast<int>(dim), ff, rng);
            std::vector<float> ref_out(dim, 0.0f), simd_out(dim, 0.0f);
            float *rp = ref_out.data(), *sp = simd_out.data();
            fv2::fused_expert_eval(mp.first, wg.data(), rows::row_bytes(mp.first, dim),
                                   mp.second, wu.data(), rows::row_bytes(mp.second, dim),
                                   rows::kTypeIQ4_NL, wd.data(), rows::row_bytes(rows::kTypeIQ4_NL, ff),
                                   dim, ff, 7.0f, &ap, 1, &rp, static_cast<int>(rows::Tier::Scalar));
            fv2::fused_expert_eval(mp.first, wg.data(), rows::row_bytes(mp.first, dim),
                                   mp.second, wu.data(), rows::row_bytes(mp.second, dim),
                                   rows::kTypeIQ4_NL, wd.data(), rows::row_bytes(rows::kTypeIQ4_NL, ff),
                                   dim, ff, 7.0f, &ap, 1, &sp, -1);
            for (int64_t i = 0; i < dim; ++i) {
                CHECK(float_bit_eq(ref_out[i], simd_out[i]),
                      "fused_expert_eval mixed (%s,%s->IQ4_NL) i=%lld mismatch",
                      type_name(mp.first), type_name(mp.second), static_cast<long long>(i));
            }
        }
        // Also test direct iq4_nl_rows_x86 / avx2 / vnni and fused_gu_swiglu_rows
        std::vector<uint8_t> w_nl, wu_nl;
        fill_quant_weights(rows::kTypeIQ4_NL, w_nl, 64, 512, rng);
        fill_quant_weights(rows::kTypeIQ4_NL, wu_nl, 64, 512, rng);
        const std::size_t rb_nl = rows::row_bytes(rows::kTypeIQ4_NL, 512);
        std::vector<float> r_sc(64), r_a2(64), r_vn(64), r_x86(64), r_gu_sc(64), r_gu_auto(64);
        float *p_sc = r_sc.data(), *p_a2 = r_a2.data(), *p_vn = r_vn.data(), *p_x86 = r_x86.data();
        rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(w_nl.data(), rb_nl, 512, &ap, 1, 0, 64, &p_sc);
        fv2::iq4_nl_rows_avx2(w_nl.data(), rb_nl, 512, &ap, 1, 0, 64, &p_a2);
        fv2::iq4_nl_rows_vnni(w_nl.data(), rb_nl, 512, &ap, 1, 0, 64, &p_vn);
        fv2::iq4_nl_rows_x86(w_nl.data(), rb_nl, 512, &ap, 1, 0, 64, &p_x86);
        for (int i = 0; i < 64; ++i) {
            CHECK(float_bit_eq(r_sc[i], r_a2[i]) && float_bit_eq(r_sc[i], r_vn[i]) && float_bit_eq(r_sc[i], r_x86[i]),
                  "direct iq4_nl_rows mismatch at i=%d", i);
        }
        float *pgs = r_gu_sc.data(), *pga = r_gu_auto.data();
        fv2::fused_gu_swiglu_rows(rows::kTypeIQ4_NL, w_nl.data(), rb_nl, rows::kTypeIQ4_NL, wu_nl.data(), rb_nl,
                                  512, 7.0f, &ap, 1, 0, 64, &pgs, static_cast<int>(rows::Tier::Scalar));
        fv2::fused_gu_swiglu_rows(rows::kTypeIQ4_NL, w_nl.data(), rb_nl, rows::kTypeIQ4_NL, wu_nl.data(), rb_nl,
                                  512, 7.0f, &ap, 1, 0, 64, &pga, -1);
        for (int i = 0; i < 64; ++i) CHECK(float_bit_eq(r_gu_sc[i], r_gu_auto[i]), "fused_gu_swiglu_rows mismatch");
    }

    // 1D. Edge-case parity for all active tiers: small/tail k, single-row & odd-row slices, extreme -128 Q8_0 weights
    for (rows::Tier tier : tiers_to_test) {
        for (int tp : {rows::kTypeQ8_0, rows::kTypeIQ4_NL}) {
            for (int64_t k_edge : {int64_t(32), int64_t(96), int64_t(288)}) {
                const int n_rows = 5;
                std::vector<uint8_t> w_edge;
                fill_quant_weights(tp, w_edge, n_rows, k_edge, rng);
                if (tp == rows::kTypeQ8_0) {
                    // Stress -128 signed weight bytes in Q8_0 blocks against extreme [-127, 127] activations
                    for (size_t b = 0; b + 34 <= w_edge.size(); b += 34) {
                        w_edge[b + 2] = static_cast<uint8_t>(static_cast<int8_t>(-128));
                        w_edge[b + 3] = static_cast<uint8_t>(static_cast<int8_t>(-128));
                    }
                }
                const std::size_t rb_e = rows::row_bytes(tp, k_edge);
                std::vector<ActBlock> act_e;
                fill_activations(act_e, k_edge, rng);
                if (!act_e.empty()) { act_e[0].q[0] = -127; act_e[0].q[1] = 127; }
                const void* ap_e = act_e.data();
                for (auto slice : std::vector<std::pair<int,int>>{{0, 1}, {1, 2}, {0, 5}, {1, 4}}) {
                    std::vector<float> ref_e(n_rows, -9.0f), got_e(n_rows, -9.0f);
                    float *rp = ref_e.data(), *gp = got_e.data();
                    rows::scalar_kernels().for_type(tp)(w_edge.data(), rb_e, k_edge, &ap_e, 1, slice.first, slice.second, &rp);
                    fv2::dot_rows_v2(tp, w_edge.data(), rb_e, k_edge, &ap_e, 1, slice.first, slice.second, &gp, static_cast<int>(tier));
                    for (int r = 0; r < n_rows; ++r) {
                        CHECK(float_bit_eq(ref_e[r], got_e[r]),
                              "edge dot_rows_v2 %s tier=%d k=%lld [%d,%d) r=%d mismatch",
                              type_name(tp), static_cast<int>(tier), static_cast<long long>(k_edge),
                              slice.first, slice.second, r);
                    }
                }
            }
        }
    }

    const auto snap = fv2::dispatch_stats_snapshot();
    std::printf("  PASS: 0-ULP bit-exact across ALL 12 formats + mixed GU + tails! active_tier=%s "
                "(vnni_hits=%llu, avx2_hits=%llu, iq4_nl_simd=%llu, swiglu_blocks=%llu, expert_evals=%llu)\n",
                fv2::active_tier() == rows::Tier::Vnni ? "VNNI" :
                (fv2::active_tier() == rows::Tier::AvxVnni ? "AVXVNNI" :
                (fv2::active_tier() == rows::Tier::Avx2 ? "AVX2" : "SCALAR")),
                static_cast<unsigned long long>(snap.fused_gu_vnni_hits),
                static_cast<unsigned long long>(snap.fused_gu_avx2_hits),
                static_cast<unsigned long long>(snap.iq4_nl_simd_hits),
                static_cast<unsigned long long>(snap.simd_swiglu_blocks),
                static_cast<unsigned long long>(snap.expert_eval_calls));
#if defined(__x86_64__) || defined(_M_X64)
    CHECK(snap.fused_gu_quant_calls > 0 && snap.iq4_nl_simd_hits > 0 && snap.simd_swiglu_blocks > 0 &&
          snap.expert_eval_calls > 0, "zero-env dispatch telemetry must be non-zero");
#else
    CHECK(snap.fused_gu_quant_calls > 0 && snap.expert_eval_calls > 0,
          "non-x86 fallback telemetry must be non-zero");
#endif
    return true;
}

// =================================================================================================
// TEST 2: Microbenchmark (Real Hy4.1 Expert Geometry dim=1536, ff=1536)
// =================================================================================================
bool bench_fused_gu_cpu() {
#if !defined(__x86_64__) && !defined(_M_X64)
    std::printf("[Test 2] Skipping x86 AVX2/VNNI microbenchmark on non-x86_64 target.\n");
    return true;
#else
    std::printf("[Test 2] Microbenchmark: Fused GU+SwiGLU+Q8_1 vs Unfused own_rows (dim=1536, ff=1536, nt=1)...\n");
    std::mt19937 rng(777u);
    const int64_t dim = 1536, ff = 1536;
    const int bench_types[] = {
        rows::kTypeIQ2_XXS, rows::kTypeIQ2_S, rows::kTypeQ2_K, rows::kTypeQ3_K,
        rows::kTypeQ4_K,    rows::kTypeQ6_K,  rows::kTypeIQ4_XS, rows::kTypeIQ4_NL,
    };

    std::vector<ActBlock> act;
    fill_activations(act, dim, rng);
    const void* ap = act.data();
    std::vector<float> g_buf(ff), u_buf(ff), h_buf(ff);
    std::vector<ActBlock> hq_ref(ff / 32), hq_new(ff / 32);

    const rows::Tier best_tier = fv2::active_tier();
    const rows::Kernels& old_best = (best_tier == rows::Tier::Vnni) ? rows::kernels(rows::Tier::Vnni)
                                  : (best_tier == rows::Tier::AvxVnni) ? rows::kernels(rows::Tier::AvxVnni)
                                  : (best_tier == rows::Tier::Avx2) ? rows::kernels(rows::Tier::Avx2)
                                                                    : rows::scalar_kernels();
    const rows::Kernels& old_avx2 = rows::available(rows::Tier::Avx2) ? rows::kernels(rows::Tier::Avx2)
                                                                      : rows::scalar_kernels();

    auto run_unfused = [&](const rows::Kernels& k_ref, int tp, const uint8_t* wg, const uint8_t* wu,
                           std::size_t rb, ActBlock* hq_dst) {
        const rows::DotRowsFn fn = k_ref.for_type(tp);
        float *gp = g_buf.data(), *up = u_buf.data();
        fn(wg, rb, dim, &ap, 1, 0, static_cast<int>(ff), &gp);
        fn(wu, rb, dim, &ap, 1, 0, static_cast<int>(ff), &up);
        for (int64_t r = 0; r < ff; ++r) {
            float gv = std::fmin(g_buf[r], 7.0f);
            float uv = std::fmax(-7.0f, std::fmin(u_buf[r], 7.0f));
            const float s = own::own_silu(gv);
            volatile float h = s * uv;
            h_buf[r] = h;
        }
        k_ref.quant(h_buf.data(), ff, hq_dst);
    };

    const int warmup = 6;
    const int iters = 40;
    std::printf("  %-8s | %10s | %10s | %8s | %10s | %10s | %8s\n",
                "Quant", "OldAVX2 us", "NewAVX2 us", "AVX2 +% ", "OldBest us", "NewBest us", "Best +% ");
    std::printf("  ---------+------------+------------+----------+------------+------------+---------\n");

    for (int tp : bench_types) {
        std::vector<uint8_t> wg, wu;
        fill_quant_weights(tp, wg, static_cast<int>(ff), dim, rng);
        fill_quant_weights(tp, wu, static_cast<int>(ff), dim, rng);
        const std::size_t rb = rows::row_bytes(tp, dim);
        void* hq_p = hq_new.data();

        // Sanity parity check before timing
        run_unfused(old_best, tp, wg.data(), wu.data(), rb, hq_ref.data());
        fv2::fused_gu_swiglu_quant_rows(tp, wg.data(), rb, tp, wu.data(), rb, dim, 7.0f,
                                        &ap, 1, 0, static_cast<int>(ff), &hq_p, nullptr, static_cast<int>(best_tier));
        CHECK(std::memcmp(hq_ref.data(), hq_new.data(), (ff / 32) * sizeof(ActBlock)) == 0,
              "bench parity mismatch on %s", type_name(tp));

        auto time_us = [&](auto&& fn) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
        };

        const double old_a2 = time_us([&] { run_unfused(old_avx2, tp, wg.data(), wu.data(), rb, hq_ref.data()); });
        const double new_a2 = time_us([&] {
            fv2::fused_gu_swiglu_quant_rows(tp, wg.data(), rb, tp, wu.data(), rb, dim, 7.0f,
                                            &ap, 1, 0, static_cast<int>(ff), &hq_p, nullptr,
                                            static_cast<int>(rows::Tier::Avx2));
        });
        const double old_b = time_us([&] { run_unfused(old_best, tp, wg.data(), wu.data(), rb, hq_ref.data()); });
        const double new_b = time_us([&] {
            fv2::fused_gu_swiglu_quant_rows(tp, wg.data(), rb, tp, wu.data(), rb, dim, 7.0f,
                                            &ap, 1, 0, static_cast<int>(ff), &hq_p, nullptr,
                                            static_cast<int>(best_tier));
        });
        const double gain_a2 = (old_a2 / new_a2 - 1.0) * 100.0;
        const double gain_b  = (old_b / new_b - 1.0) * 100.0;
        std::printf("  %-8s | %10.1f | %10.1f | %+7.1f%% | %10.1f | %10.1f | %+7.1f%%\n",
                    type_name(tp), old_a2, new_a2, gain_a2, old_b, new_b, gain_b);
    }

    // Standalone IQ4_NL single-matrix speedup (x86 SIMD vs scalar!)
    {
        std::vector<uint8_t> w_nl;
        fill_quant_weights(rows::kTypeIQ4_NL, w_nl, static_cast<int>(ff), dim, rng);
        const std::size_t rb = rows::row_bytes(rows::kTypeIQ4_NL, dim);
        std::vector<float> out_buf(ff);
        float* op = out_buf.data();
        const rows::DotRowsFn sc_fn = rows::scalar_kernels().for_type(rows::kTypeIQ4_NL);
        auto time_us = [&](auto&& fn) -> double {
            for (int i = 0; i < 4; ++i) fn();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 30; ++i) fn();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
        };
        const double sc_us = time_us([&] { sc_fn(w_nl.data(), rb, dim, &ap, 1, 0, static_cast<int>(ff), &op); });
        const double a2_us = time_us([&] { fv2::iq4_nl_rows_avx2(w_nl.data(), rb, dim, &ap, 1, 0, static_cast<int>(ff), &op); });
        const double vn_us = time_us([&] { fv2::iq4_nl_rows_x86(w_nl.data(), rb, dim, &ap, 1, 0, static_cast<int>(ff), &op); });
        std::printf("  IQ4_NL 1-matrix (1536x1536): scalar=%.1f us | AVX2=%.1f us (%.2fx) | Best=%.1f us (%.2fx)\n",
                    sc_us, a2_us, sc_us / a2_us, vn_us, sc_us / vn_us);
        CHECK(sc_us > a2_us * 2.0, "expected x86 SIMD IQ4_NL to be >2x faster than scalar");
    }
    return true;
#endif
}

// =================================================================================================
// TEST 3: ARM64 NEON Extended Kernels (IQ2_S, Q2_K, IQ3_S, Q5_K, IQ4_XS, IQ4_NL) Linkage & Parity
// =================================================================================================
bool test_neon_ext_module() {
    std::printf("[Test 3] neon_iq2s_q2k API, dispatch, and 0-ULP parity (compiled_arm64=%d, dotprod=%d)...\n",
                nv2::neon_ext_compiled() ? 1 : 0, nv2::neon_ext_has_dotprod() ? 1 : 0);
    nv2::neon_ext_stats().reset();
    std::mt19937 rng(333u);

    const std::pair<int, rows::DotRowsFn> entries[6] = {
        {rows::kTypeIQ2_S,  nv2::iq2_s_rows_neon_v2},
        {rows::kTypeQ2_K,   nv2::q2_k_rows_neon_v2},
        {rows::kTypeIQ3_S,  nv2::iq3_s_rows_neon_v2},
        {rows::kTypeQ5_K,   nv2::q5_k_rows_neon_v2},
        {rows::kTypeIQ4_XS, nv2::iq4_xs_rows_neon_v2},
        {rows::kTypeIQ4_NL, nv2::iq4_nl_rows_neon_v2},
    };
    const int64_t k = 512;
    const int n_rows = 35;
    std::vector<ActBlock> act0, act1;
    fill_activations(act0, k, rng);
    fill_activations(act1, k, rng);
    const void* acts[2] = {act0.data(), act1.data()};

    for (const auto& e : entries) {
        if (nv2::neon_ext_compiled()) {
            CHECK(nv2::neon_ext_for_type(e.first) == e.second, "neon_ext_for_type(%s) mismatch", type_name(e.first));
        } else {
            CHECK(nv2::neon_ext_for_type(e.first) == nullptr, "expected nullptr on non-ARM64");
        }
        std::vector<uint8_t> w;
        fill_quant_weights(e.first, w, n_rows, k, rng);
        const std::size_t rb = rows::row_bytes(e.first, k);
        for (int nt : {1, 2}) {
            std::vector<float> ref0(n_rows), ref1(n_rows), got0(n_rows), got1(n_rows);
            float* rp[2] = {ref0.data(), ref1.data()};
            float* gp[2] = {got0.data(), got1.data()};
            rows::scalar_kernels().for_type(e.first)(w.data(), rb, k, acts, nt, 0, n_rows, rp);
            e.second(w.data(), rb, k, acts, nt, 0, n_rows, gp);
            for (int r = 0; r < n_rows; ++r) {
                CHECK(float_bit_eq(ref0[r], got0[r]), "neon_v2 %s nt=%d t=0 r=%d mismatch", type_name(e.first), nt, r);
                if (nt == 2) CHECK(float_bit_eq(ref1[r], got1[r]), "neon_v2 %s nt=2 t=1 r=%d mismatch", type_name(e.first), r);
            }
        }
    }

    // Tail-length IQ4_NL NEON check (k = 96, 160 -> non-multiple of 8 blocks)
    for (int64_t kt : {int64_t{96}, int64_t{160}}) {
        std::vector<uint8_t> wt;
        fill_quant_weights(rows::kTypeIQ4_NL, wt, 11, kt, rng);
        const std::size_t rbt = rows::row_bytes(rows::kTypeIQ4_NL, kt);
        std::vector<ActBlock> at;
        fill_activations(at, kt, rng);
        const void* ap = at.data();
        std::vector<float> ref(11), got(11);
        float *rp = ref.data(), *gp = got.data();
        rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(wt.data(), rbt, kt, &ap, 1, 0, 11, &rp);
        nv2::iq4_nl_rows_neon_v2(wt.data(), rbt, kt, &ap, 1, 0, 11, &gp);
        for (int r = 0; r < 11; ++r) {
            CHECK(float_bit_eq(ref[r], got[r]), "neon_v2 IQ4_NL tail k=%lld r=%d mismatch",
                  static_cast<long long>(kt), r);
        }
    }

    // Fused NEON GU + SwiGLU + Rule-E Q8_1 parity check
    {
        std::vector<uint8_t> wg, wu;
        fill_quant_weights(rows::kTypeIQ2_S, wg, 64, k, rng);
        fill_quant_weights(rows::kTypeQ2_K, wu, 64, k, rng);
        std::vector<ActBlock> ref_hq(2), got_hq(2);
        std::vector<float> ref_ff(64), got_ff(64);
        void *rhp = ref_hq.data(), *ghp = got_hq.data();
        float *rfp = ref_ff.data(), *gfp = got_ff.data();
        fv2::fused_gu_swiglu_quant_rows(rows::kTypeIQ2_S, wg.data(), rows::row_bytes(rows::kTypeIQ2_S, k),
                                        rows::kTypeQ2_K, wu.data(), rows::row_bytes(rows::kTypeQ2_K, k),
                                        k, 7.0f, acts, 1, 0, 64, &rhp, &rfp, static_cast<int>(rows::Tier::Scalar));
        nv2::neon_fused_gu_swiglu_quant_rows(rows::kTypeIQ2_S, wg.data(), rows::row_bytes(rows::kTypeIQ2_S, k),
                                             rows::kTypeQ2_K, wu.data(), rows::row_bytes(rows::kTypeQ2_K, k),
                                             k, 7.0f, acts, 1, 0, 64, &ghp, &gfp);
        for (int r = 0; r < 64; ++r) CHECK(float_bit_eq(ref_ff[r], got_ff[r]), "neon fused ff mismatch");
        CHECK(std::memcmp(ref_hq.data(), got_hq.data(), 2 * sizeof(ActBlock)) == 0, "neon fused ActBlock mismatch");
    }

    const auto& st = nv2::neon_ext_stats();
    CHECK(st.iq2_s_calls.load() > 0 && st.q2_k_calls.load() > 0 && st.iq3_s_calls.load() > 0 &&
          st.q5_k_calls.load() > 0 && st.iq4_xs_calls.load() > 0 && st.iq4_nl_calls.load() > 0 &&
          st.fused_gu_calls.load() > 0, "all 6 NEON counters must fire");
    std::printf("  PASS: all 6 NEON entry points + fused GU verified 0-ULP!\n");
    return true;
}

// =================================================================================================
// TEST 4: DFly2.1 2-Branch Speculative Fork Tree (100% Lossless Greedy + Stochastic + Compaction)
// =================================================================================================
bool test_dfly_tree() {
    std::printf("[Test 4] dfly_tree.hpp (2-branch fork, 200-traj lossless greedy, 100K stochastic TVD, compaction)...\n");

    // 4A. Confident linear chain -> stays linear
    {
        const int32_t t1[5] = {10, 20, 30, 40, 50};
        const float   p1[5] = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        const int32_t t2[5] = {11, 21, 31, 41, 51};
        const float   p2[5] = {0.03f, 0.04f, 0.04f, 0.05f, 0.05f};
        DflyForkConfig cfg; cfg.max_nodes = 8;
        const DflyTreePlan plan = select_two_branch_fork_top2(1, t1, p1, t2, p2, 5, cfg);
        CHECK(plan.is_linear() && plan.branch2_len == 0 && plan.T == 6, "confident chain must stay linear");
    }

    // 4B. Uncertain fork point in pairwise selector -> creates 2nd branch with positive EV gain
    {
        const int R = 5, K = 4;
        std::vector<float> scores((1 + (R - 1) * K) * K, -4.0f);
        std::vector<int32_t> cands(R * K);
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < K; ++j) cands[i * K + j] = 100 * (i + 1) + j;
        // Step 0: confident (j=0: ~0.93)
        scores[0] = 3.0f; scores[1] = 0.0f;
        // Step 1 given prev j=0 (block = 1 + 0*K + 0 = 1): split! j=0 (~0.52) vs j=1 (~0.42)
        scores[1 * K + 0] = 2.0f; scores[1 * K + 1] = 1.78f;
        // Step 2 given primary j=0 (block = 1 + 1*K + 0 = 5): moderate (j=0)
        scores[5 * K + 0] = 1.2f; scores[5 * K + 1] = 0.2f;
        // Step 2 given alt j=1 (block = 1 + 1*K + 1 = 6): strong continuation (j=2: ~0.88)!
        scores[6 * K + 2] = 3.2f; scores[6 * K + 0] = 0.5f;
        // Step 3 given alt cont j=2 (block = 1 + 2*K + 2 = 11): strong continuation (j=3)!
        scores[11 * K + 3] = 3.0f; scores[11 * K + 0] = 0.2f;

        DflyForkConfig cfg; cfg.max_nodes = 8; cfg.max_branch2_len = 3;
        const DflyTreePlan plan = select_two_branch_fork_pairwise(7, scores.data(), cands.data(), R, K, cfg);
        CHECK(!plan.is_linear() && plan.fork_depth == 1 && plan.fork_parent == 1 && plan.branch2_len >= 2,
              "expected fork at depth=1 with >=2 alt nodes (got fork=%d b2=%d)", plan.fork_depth, plan.branch2_len);
        CHECK(plan.expected_tokens() > plan.expected_linear_tokens() + 0.15,
              "expected positive EV gain from 2nd branch");
        // Topological & ancestor mask invariants
        for (int u = 1; u < plan.T; ++u) {
            CHECK(plan.parent[u] >= 0 && plan.parent[u] < u, "topological violation at u=%d", u);
            CHECK(plan.depth[u] == plan.depth[plan.parent[u]] + 1, "depth mismatch at u=%d", u);
            CHECK(plan.anc_mask[u] == (plan.anc_mask[plan.parent[u]] | (1u << plan.parent[u])),
                  "anc_mask mismatch at u=%d", u);
        }
        // DFS op packer check
        int32_t ops[DflyTreePlan::kMaxNodes];
        const int max_sp = pack_dfly_tree_dfs_ops(plan, ops);
        CHECK(max_sp >= 1 && max_sp <= 3 && ((ops[0] >> 16) & 1) == 0, "DFS packer fork mismatch");
    }

    // 4C. 200-trajectory 100% lossless bit-exact greedy equivalence vs T=1 AR decode + compaction check!
    {
        auto target_next = [](uint64_t ctx_hash) noexcept -> int32_t {
            uint64_t z = ctx_hash * 0x9E3779B97F4A7C15ULL;
            z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL; z ^= z >> 27;
            return static_cast<int32_t>(z % 16u);
        };
        auto step_hash = [](uint64_t h, int32_t tok) noexcept -> uint64_t {
            return (h * 1315423911ULL) ^ static_cast<uint64_t>(tok + 0x9E3779B9u);
        };

        std::mt19937 rng(4242u);
        int secondary_hits = 0;
        int compactions = 0;
        for (int traj = 0; traj < 200; ++traj) {
            const int len = 40;
            const int32_t seed_tok = traj % 16;
            // Reference T=1 AR decode
            std::vector<int32_t> ar_seq;
            ar_seq.push_back(seed_tok);
            uint64_t ar_h = step_hash(0x12345678ULL + static_cast<uint64_t>(traj), seed_tok);
            while (static_cast<int>(ar_seq.size()) < len) {
                const int32_t nxt = target_next(ar_h);
                ar_seq.push_back(nxt);
                ar_h = step_hash(ar_h, nxt);
            }

            // 2-branch speculative tree decode with KV buffer compaction check
            std::vector<int32_t> tree_seq;
            tree_seq.push_back(seed_tok);
            uint64_t base_h = step_hash(0x12345678ULL + static_cast<uint64_t>(traj), seed_tok);
            std::vector<uint64_t> kv_hashes(static_cast<std::size_t>(len + 16), 0ULL);
            kv_hashes[0] = base_h;
            int32_t cache_len = 1;

            while (static_cast<int>(tree_seq.size()) < len) {
                // Build a 2-branch plan where branch1 or branch2 sometimes matches the oracle
                int32_t t1[5], t2[5];
                float p1[5], p2[5];
                uint64_t h_sim = base_h;
                for (int i = 0; i < 5; ++i) {
                    const int32_t gold = target_next(h_sim);
                    const int mode = static_cast<int>(rng() % 3u);
                    if (mode == 0) {
                        t1[i] = gold; t2[i] = (gold + 1) % 16; p1[i] = 0.62f; p2[i] = 0.30f;
                    } else if (mode == 1) {
                        // Target matches the 2nd branch!
                        t1[i] = (gold + 1) % 16; t2[i] = gold; p1[i] = 0.55f; p2[i] = 0.35f;
                    } else {
                        t1[i] = (gold + 2) % 16; t2[i] = (gold + 3) % 16; p1[i] = 0.50f; p2[i] = 0.32f;
                    }
                    h_sim = step_hash(h_sim, t1[i]);
                }
                DflyForkConfig cfg; cfg.max_nodes = 8; cfg.max_fork_step = 2; cfg.min_ev_gain = 0.05f;
                const DflyTreePlan plan = select_two_branch_fork_top2(tree_seq.back(), t1, p1, t2, p2, 5, cfg);

                // Compute exact causal context hash at every tree node u using plan.parent[u]
                uint64_t node_h[DflyTreePlan::kMaxNodes];
                int32_t target_arg[DflyTreePlan::kMaxNodes];
                node_h[0] = base_h;
                kv_hashes[static_cast<std::size_t>(cache_len - 1)] = node_h[0];
                target_arg[0] = target_next(node_h[0]);
                for (int u = 1; u < plan.T; ++u) {
                    node_h[u] = step_hash(node_h[plan.parent[u]], plan.tok[u]);
                    kv_hashes[static_cast<std::size_t>(cache_len - 1 + u)] = node_h[u];
                    target_arg[u] = target_next(node_h[u]);
                }

                const DflyTreeVerifyResult vr = verify_tree_greedy(plan, target_arg);
                if (vr.took_secondary_branch) ++secondary_hits;
                const int32_t base_pos = cache_len - 1;
                const DflyTreeCommitPlan cp = build_tree_commit_plan(plan, vr, base_pos);
                if (cp.needs_compact) {
                    for (int c = 0; c < cp.copy_count; ++c) {
                        CHECK(cp.copies[c].src_pos > cp.copies[c].dst_pos, "in-place compaction must have src > dst");
                    }
                    apply_tree_compaction_inplace(kv_hashes.data(), 1, cp);
                    ++compactions;
                }
                for (int k = 0; k < vr.emitted_count && static_cast<int>(tree_seq.size()) < len; ++k) {
                    tree_seq.push_back(vr.emitted[k]);
                    base_h = step_hash(base_h, vr.emitted[k]);
                }
                cache_len = cp.new_cache_len;
                // Verify compacted KV hash at last accepted node matches true prefix hash up to second-to-last token!
                CHECK(kv_hashes[static_cast<std::size_t>(cp.new_cache_len - 1)] == node_h[cp.last_accepted_node],
                      "KV compaction hash mismatch on traj=%d", traj);
            }
            CHECK(tree_seq == ar_seq, "greedy tree decode diverged from T=1 AR decode on traj=%d!", traj);
        }
        CHECK(secondary_hits > 100 && compactions > 100,
              "expected heavy 2nd-branch hits & compactions (got sec=%d comp=%d)", secondary_hits, compactions);
        std::printf("  PASS: 200/200 greedy trajectories 100%% bit-exact (secondary_branch_hits=%d, compactions=%d)\n",
                    secondary_hits, compactions);
    }

    // 4D. 100,000-draw multi-branch stochastic verification TVD check (zero sampling bias!)
    {
        const int V = 6;
        // Build a 2-branch fork at root (0 -> child 1 tok=1 q=0.50, child 2 tok=2 q=0.30)
        DflyTreePlan plan{};
        plan.T = 3;
        plan.tok[0] = 0; plan.parent[0] = -1; plan.depth[0] = 0; plan.reach[0] = 1.0f; plan.cond_prob[0] = 1.0f;
        plan.tok[1] = 1; plan.parent[1] = 0;  plan.depth[1] = 1; plan.reach[1] = 0.50f; plan.cond_prob[1] = 0.50f;
        plan.tok[2] = 2; plan.parent[2] = 0;  plan.depth[2] = 1; plan.reach[2] = 0.30f; plan.cond_prob[2] = 0.30f;
        plan.branch1_len = 1; plan.branch2_len = 1; plan.fork_depth = 0; plan.fork_parent = 0;

        // Target distribution P at root (node 0) and arbitrary valid distributions at nodes 1, 2
        const float P[3 * V] = {
            0.05f, 0.35f, 0.40f, 0.10f, 0.06f, 0.04f,  // node 0: tok1 under-estimated (0.35<0.50), tok2 over-estimated (0.40>0.30)
            0.20f, 0.20f, 0.20f, 0.20f, 0.10f, 0.10f,  // node 1
            0.10f, 0.30f, 0.10f, 0.20f, 0.20f, 0.10f,  // node 2
        };
        std::mt19937 rng(98765u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        int counts[V] = {};
        const int N = 100000;
        for (int i = 0; i < N; ++i) {
            float ua[4] = {u01(rng), u01(rng), u01(rng), u01(rng)};
            const DflyTreeVerifyResult vr = verify_tree_stochastic(plan, P, V, ua, u01(rng));
            CHECK(vr.emitted_count >= 1 && vr.emitted[0] >= 0 && vr.emitted[0] < V, "invalid stochastic emission");
            ++counts[vr.emitted[0]];
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(N);
            tvd += 0.5 * std::fabs(emp - static_cast<double>(P[v]));
        }
        std::printf("  PASS: 100,000-draw multi-branch stochastic TVD = %.5f (< 0.008 lossless bound)\n", tvd);
        CHECK(tvd < 0.008, "stochastic multi-branch rejection sampling biased: TVD=%.5f", tvd);
    }

    // 4E. Regime gate hysteresis check
    {
        DflyTreeRegimeGate gate;
        for (int i = 0; i < 6; ++i) gate.observe(2, 2.2);
        CHECK(gate.active, "gate should activate after low-accept warmup");
        gate.observe(3, 3.5);
        CHECK(gate.active, "gate should stay active inside hysteresis band");
        for (int i = 0; i < 25; ++i) gate.observe(6, 5.5);
        CHECK(!gate.active, "gate should deactivate on high-accept runs");
    }
    return true;
}

// =================================================================================================
// TEST 5: Suffix-SAM (128K Incremental SAM + Numeric Extrapolation + Shadow Code / JSON / Diff)
// =================================================================================================
struct ByteCodec {
    std::array<char, 256> chars{};
    ByteCodec() {
        for (int i = 0; i < 256; ++i) chars[i] = static_cast<char>(i);
    }
    static bool piece(void* ctx, int32_t id, const char** data, std::size_t* len) {
        auto* self = static_cast<ByteCodec*>(ctx);
        if (id < 0 || id >= 256) return false;
        *data = &self->chars[static_cast<std::size_t>(id)];
        *len = 1;
        return true;
    }
    static bool decode(void* /*ctx*/, const int32_t* ids, std::size_t n, std::string& out) {
        out.clear();
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (ids[i] >= 0 && ids[i] < 256) out.push_back(static_cast<char>(ids[i]));
        }
        return true;
    }
    static bool encode(void* /*ctx*/, const char* data, std::size_t len, std::vector<int32_t>& out) {
        out.clear();
        out.reserve(len);
        for (std::size_t i = 0; i < len; ++i) out.push_back(static_cast<uint8_t>(data[i]));
        return true;
    }
    SuffixShadowCodec make() { return SuffixShadowCodec{this, piece, decode, encode}; }
};

std::vector<int32_t> str_to_bytes(const std::string& s) {
    std::vector<int32_t> v;
    v.reserve(s.size());
    for (unsigned char c : s) v.push_back(static_cast<int32_t>(c));
    return v;
}

std::string bytes_to_str(const int32_t* p, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s.push_back(static_cast<char>(p[i]));
    return s;
}

bool test_suffix_sam() {
    std::printf("[Test 5] suffix_sam.hpp (128K SAM, numeric poly/pad/table, line-stripped/JSON/diff shadows)...\n");

    // 5A. 128K Incremental SAM ingest + long-range recall + multi-branch + propose_after_sam
    {
        SuffixSamDrafter d(3, 32);
        const int32_t needle[12] = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012};
        std::vector<int32_t> big(131072);
        for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<int32_t>((i * 2654435761ULL >> 16) % 4000u + 100u);
        for (int i = 0; i < 12; ++i) big[1000 + i] = needle[i];
        // Add a second occurrence with a different branch at offset 70000 to test multi-branch ranking
        for (int i = 0; i < 6; ++i) big[70000 + i] = needle[i];
        big[70006] = 9999; big[70007] = 9998;
        // Place 6-token query prefix at the tail of the 128K sequence
        for (int i = 0; i < 6; ++i) big[big.size() - 6 + i] = needle[i];

        const auto t0 = std::chrono::steady_clock::now();
        d.append(big.data(), big.size());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        SamProposal prop{};
        CHECK(d.propose_sam(8, prop), "128K SAM must find match back across 128K tokens");
        CHECK(prop.match_len >= 6 && prop.n_branches >= 2,
              "expected match_len>=6 and >=2 branches (got len=%d br=%d)", prop.match_len, prop.n_branches);
        // More recent occurrence (70000 -> 9999) or older (1000 -> 9007) both present in top-2 branches
        const int32_t b0 = prop.branches[0].next_tok, b1 = prop.branches[1].next_tok;
        CHECK((b0 == 9999 && b1 == 9007) || (b0 == 9007 && b1 == 9999),
              "unexpected multi-branch tokens: %d, %d", b0, b1);

        // Chained propose_after_sam without mutating state
        const int32_t extra[2] = {9007, 9008};
        SamProposal chained{};
        CHECK(d.propose_after_sam(extra, 2, 4, chained), "propose_after_sam failed");
        CHECK(chained.branches[0].cont_toks[0] == 9009 && chained.branches[0].cont_toks[1] == 9010,
              "chained continuation mismatch: got %d, %d", chained.branches[0].cont_toks[0], chained.branches[0].cont_toks[1]);
        CHECK(d.size() == 131072 && d.sam_memory_bytes() < 32u * 1024u * 1024u,
              "128K SAM memory exceeded 32 MB: %zu bytes", d.sam_memory_bytes());
        std::printf("  PASS: 128K SAM ingest=%.1f ms, states=%zu, mem=%.2f MB, multi-branch=OK\n",
                    ms, d.sam_state_count(), static_cast<double>(d.sam_memory_bytes()) / (1024.0 * 1024.0));
    }

    // 5B. Polynomial numeric progression (linear, zero-padded, quadratic, multi-column, custom digit table)
    {
        int32_t out[32];
        // Linear 1, 2, 3, 4,
        auto h1 = str_to_bytes("1, 2, 3, 4, ");
        int k1 = numeric_progression_draft(h1, '0', 10, out);
        CHECK(k1 >= 6 && bytes_to_str(out, 6) == "5, 6, ", "linear numeric draft failed: '%s'", bytes_to_str(out, k1).c_str());

        // Zero-padded IDs: item_001\nitem_002\nitem_003\nitem_004\nitem_
        auto h2 = str_to_bytes("item_001\nitem_002\nitem_003\nitem_004\nitem_");
        int k2 = numeric_progression_draft(h2, '0', 12, out);
        CHECK(k2 >= 9 && bytes_to_str(out, 9) == "005\nitem_", "zero-padded numeric draft failed: '%s'", bytes_to_str(out, k2).c_str());

        // Quadratic: 1, 4, 9, 16, 25,
        auto h3 = str_to_bytes("1, 4, 9, 16, 25, ");
        int k3 = numeric_progression_draft(h3, '0', 8, out);
        CHECK(k3 >= 6 && bytes_to_str(out, 6) == "36, 49", "quadratic numeric draft failed: '%s'", bytes_to_str(out, k3).c_str());

        // Multi-column table: 1:10\n2:20\n3:30\n4:40\n
        auto h4 = str_to_bytes("1:10\n2:20\n3:30\n4:40\n");
        int k4 = numeric_progression_draft(h4, '0', 10, out);
        CHECK(k4 >= 9 && bytes_to_str(out, 9) == "5:50\n6:60", "2-column numeric draft failed: '%s'", bytes_to_str(out, k4).c_str());

        // Custom non-contiguous digit token table
        int32_t custom_digits[10] = {500, 510, 520, 530, 540, 550, 560, 570, 580, 590};
        std::vector<int32_t> h5;
        for (int n = 1; n <= 4; ++n) { h5.push_back(custom_digits[n]); h5.push_back(77); }
        int k5 = numeric_progression_draft_table(h5, custom_digits, 4, out);
        CHECK(k5 == 4 && out[0] == custom_digits[5] && out[1] == 77 && out[2] == custom_digits[6],
              "custom digit table draft failed");
    }

    // 5C. Line-number stripping (valid code formats + negative timestamp/port-map rejection)
    {
        std::string stripped;
        const std::string cat_n =
            "     1\tint compute_norm(const float* x, int n) {\n"
            "     2\t    float acc = 0.0f;\n"
            "     3\t    for (int i = 0; i < n; ++i) acc += x[i] * x[i];\n"
            "     4\t    return static_cast<int>(acc);\n"
            "     5\t}\n";
        CHECK(suffix_strip_line_numbers(cat_n, stripped), "cat -n strip failed");
        CHECK(stripped.find("int compute_norm(const float* x, int n) {\n    float acc = 0.0f;") != std::string::npos,
              "stripped output mismatch: %s", stripped.c_str());

        const std::string arrow_n =
            "  10\xE2\x86\x92""def solve(a, b):\n"
            "  11\xE2\x86\x92""    c = a + b\n"
            "  12\xE2\x86\x92""    return c * 2\n"
            "  13\xE2\x86\x92""x = solve(3, 4)\n"
            "  14\xE2\x86\x92""print(x)\n";
        CHECK(suffix_strip_line_numbers(arrow_n, stripped) && stripped.find("def solve(a, b):") == 0,
              "arrow line-number strip failed");

        const std::string timestamps = "01:10 hello\n02:11 world\n03:12 foo\n04:13 bar\n05:14 baz\n";
        CHECK(!suffix_strip_line_numbers(timestamps, stripped), "timestamps must be rejected");
        const std::string portmap = "1:80\n2:81\n3:82\n4:83\n5:84\n";
        CHECK(!suffix_strip_line_numbers(portmap, stripped), "pure-numeric port map must be rejected");
    }

    // 5D. 128K reverse-chunked lazy shadow code + JSON + diff indices
    {
        ByteCodec codec;
        SuffixSamDrafter d(6, 32);
        d.set_shadow_codec(codec.make());
        const std::string numbered_code =
            "     1\tvoid hy4_flash_kernel(float* dst, const float* src, int n) {\n"
            "     2\t    for (int idx = 0; idx < n; ++idx) {\n"
            "     3\t        dst[idx] = src[idx] * 0.5f + 1.25f;\n"
            "     4\t    }\n"
            "     5\t}\n";
        // Put the numbered code >34,000 tokens back (inside chunk 1!) to prove 128K multi-chunk scanning!
        std::string prompt = numbered_code;
        prompt.append(35000, ' ');
        for (int i = 0; i < 35000; ++i) prompt[numbered_code.size() + i] = static_cast<char>('a' + (i * 7 + i / 13) % 26);
        auto ptoks = str_to_bytes(prompt);
        d.append(ptoks.data(), ptoks.size());
        d.set_prompt_len(ptoks.size());

        // Reply crosses from line 1 -> line 2 WITHOUT line numbers ("     2\t"):
        // Raw SAM can only match after the tab (13 B), whereas LineCodeShadow matches the full 32 B across lines!
        auto reply1 = str_to_bytes("void hy4_flash_kernel(float* dst, const float* src, int n) {\n    for (int ");
        d.append(reply1.data(), reply1.size());
        int32_t draft[32];
        const int nk = d.propose(24, draft);
        CHECK(nk >= 12 && d.last_source() == SuffixSource::LineCodeShadow,
              "expected LineCodeShadow hit across >32K chunk (got nk=%d src=%d)", nk, static_cast<int>(d.last_source()));
        CHECK(bytes_to_str(draft, 12) == "idx = 0; idx", "shadow code draft mismatch: '%s'", bytes_to_str(draft, nk).c_str());

        // Now trigger JSON shadow cue (`{"code": "`) and query escaped body across line 1 -> line 2
        auto reply2 = str_to_bytes("\n{\"code\": \"void hy4_flash_kernel(float* dst, const float* src, int n) {\\n");
        d.append(reply2.data(), reply2.size());
        const int nk_j = d.propose(16, draft);
        CHECK(nk_j >= 10 && d.last_source() == SuffixSource::JsonShadow,
              "expected JsonShadow hit (got nk=%d src=%d)", nk_j, static_cast<int>(d.last_source()));
        CHECK(bytes_to_str(draft, 12) == "    for (int", "json shadow draft mismatch: '%s'", bytes_to_str(draft, nk_j).c_str());

        // Trigger Diff shadow cue (`@@ -1,5 +1,5 @@\n`) and query diff-prefixed body across line 1 -> line 2 (`\n +space`)
        auto reply3 = str_to_bytes("\n@@ -1,5 +1,5 @@\n void hy4_flash_kernel(float* dst, const float* src, int n) {\n     for (int ");
        d.append(reply3.data(), reply3.size());
        const int nk_d = d.propose(16, draft);
        CHECK(nk_d >= 10 && d.last_source() == SuffixSource::DiffShadow,
              "expected DiffShadow hit (got nk=%d src=%d)", nk_d, static_cast<int>(d.last_source()));
        CHECK(bytes_to_str(draft, 12) == "idx = 0; idx", "diff shadow draft mismatch: '%s'", bytes_to_str(draft, nk_d).c_str());
    }

    // 5E. SilenceTracker check
    {
        SuffixSilenceTracker sil;
        for (int i = 0; i < SuffixSilenceTracker::kWindow; ++i) sil.observe(8, 0);
        CHECK(sil.is_silenced(), "tracker must silence after 8 zero-yield rounds");
        for (int i = 0; i < SuffixSilenceTracker::kSilentRounds; ++i) CHECK(sil.check_and_tick(), "should stay silent");
        CHECK(!sil.check_and_tick(), "should wake after cooldown");
    }

    std::printf("  PASS: numeric poly/pad/table, line-strip, 128K multi-chunk LineCode/JSON/Diff shadows + silence tracker!\n");
    return true;
}

// =================================================================================================
// TEST 6: Per-Context-Bucket CostLearner + Persistence + CpuMoeMissPoolCalibrator
// =================================================================================================
bool test_cost_learner_and_calibrator() {
    std::printf("[Test 6] cost_learner.hpp (bucketed CostLearner, thermal split, persistence, CpuMoeMissPool)...\n");

    // 6A. Context buckets & outlier-resistant trimmed mean + interpolation/extrapolation
    CHECK(context_cost_bucket(0) == 0 && context_cost_bucket(5999) == 0 &&
          context_cost_bucket(6000) == 1 && context_cost_bucket(23999) == 1 &&
          context_cost_bucket(24000) == 2, "context_cost_bucket boundaries wrong");
    {
        CostLearner cl;
        for (int i = 0; i < 20; ++i) {
            cl.add(0, 1, (i == 19) ? 95.0 : 10.0, 1.0);  // 1 huge outlier trimmed away!
            cl.add(0, 4, (i == 19) ? 140.0 : 16.0, 1.5);
            cl.add(0, 8, (i == 19) ? 200.0 : 24.0, 2.0);
        }
        const auto tab = cl.table(0, 10, 16);
        CHECK(tab.size() == 16, "expected 16-entry extrapolated table");
        CHECK(std::fabs(tab[0] - 10.0) < 0.05 && std::fabs(tab[3] - 16.0) < 0.05 && std::fabs(tab[7] - 24.0) < 0.05,
              "trimmed mean failed to reject outlier: T1=%.3f T4=%.3f T8=%.3f", tab[0], tab[3], tab[7]);
        // Linear interpolation at T=2,3 and monotonic extrapolation T=9..16
        CHECK(std::fabs(tab[1] - 12.0) < 0.05 && std::fabs(tab[2] - 14.0) < 0.05, "interpolation error");
        for (std::size_t i = 1; i < tab.size(); ++i) CHECK(tab[i] >= tab[i - 1], "table not monotonic");
        const auto v = cl.check(40, 10);
        CHECK(v.ready && !v.disturbed, "clean learner verdict failed: ready=%d dist=%d why=%s",
              v.ready ? 1 : 0, v.disturbed ? 1 : 0, v.why.c_str());

        // Thermal state effect: add late samples (>6s busy age) that are 15% slower
        for (int i = 0; i < 15; ++i) cl.add(0, 4, 18.5, 12.0);
        CHECK(cl.state_known(0, 10) && cl.state_effect(0, 10), "expected thermal state_effect == true");
        const auto tab_therm = cl.table(0, 10, 8);
        CHECK(std::fabs(tab_therm[3] - 16.0) < 0.1, "state_effect must isolate fresh T4=16.0 (got %.3f)", tab_therm[3]);

        // Persistence round-trip + key mismatch rejection
        CostTableFile cf;
        cf.key = "RTX5080-Hy4.1-IQ2_XXS";
        cf.tables[0] = tab;
        cf.cpu_share = 0.45;
        cf.pcie_frac = 0.55;
        cf.state_effect = true;
        const std::string path = (std::filesystem::temp_directory_path() / "strata_hy4_cost_test.txt").string();
        std::string why;
        CHECK(write_cost_table_file(path, cf, why), "write_cost_table_file failed: %s", why.c_str());
        CostTableFile loaded;
        CHECK(read_cost_table_file(path, cf.key, loaded, why), "read_cost_table_file failed: %s", why.c_str());
        CHECK(loaded.tables[0].size() == 16 && std::fabs(loaded.pcie_frac - 0.55) < 1e-3 && loaded.state_effect,
              "loaded cost file values mismatch");
        CHECK(!read_cost_table_file(path, "wrong-key", loaded, why), "wrong key must fail");
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // 6B. Disturbance verdicts (drift & order inversion)
    {
        CostLearner cl;
        for (int i = 0; i < 12; ++i) cl.add(1, 4, 10.0, 1.0);
        for (int i = 0; i < 12; ++i) cl.add(1, 4, 14.0, 1.0);  // +40% drift
        const auto v = cl.check(20, 10);
        CHECK(v.disturbed && v.why.find("drift") != std::string::npos, "expected drift detection (got '%s')", v.why.c_str());
    }

    // 6C. Dynamic CpuMoeMissPool policy & online CPU-vs-PCIe calibrator
    {
        // All-resident 96 GB PRO 6000 -> dormant 0-overhead
        CpuMoeActivationInput in96{};
        in96.pool_frac = 1.0; in96.link_gbs = 50.0; in96.cpu_workers = 16;
        const auto p96 = plan_cpu_moe_activation(in96);
        CHECK(p96.dormant && !p96.cpu_miss_enabled && !p96.self_calibrate, "96 GB resident must be dormant");

        // Hybrid 16 GB RTX 5080 (PCIe 5.0 = 48 GB/s, Ryzen 9950X 15 workers)
        CpuMoeActivationInput in5080{};
        in5080.pool_frac = 0.25; in5080.link_gbs = 48.0; in5080.cpu_workers = dynamic_cpu_miss_workers(16);
        CHECK(in5080.cpu_workers == 15, "16-core host should get 15 dynamic workers");
        const auto p5080 = plan_cpu_moe_activation(in5080);
        CHECK(!p5080.dormant && p5080.cpu_miss_enabled && p5080.self_calibrate, "5080 must enable hybrid + calibration");

        // Calibrator test: fast PCIe 48 GB/s vs slow CPU 12 GB/s -> 2-streak DMA takeover (1.0), then A10 reprobe recovery!
        CpuMoeMissPoolCalibrator cal;
        const double blob_bytes = 2.0e6;  // 2 MB expert blob
        cal.configure(p5080, 48.0, blob_bytes, 1, 16, true, true);
        double cur_ms = 0.0;
        int64_t cur_jobs = 0;
        double frac = cal.current_pcie_frac();
        bool dma_won = false;
        // Streak 1 (12 windows, 25 jobs/win = 300 jobs, 166.7 us/job -> 12 GB/s CPU << 48 GB/s PCIe)
        for (int w = 0; w < 12; ++w) {
            cur_ms += 25 * 0.1667;
            cur_jobs += 25;
            double nf = cal.on_window(cur_ms, cur_jobs, frac, nullptr, nullptr, &dma_won, 1);
            if (nf >= 0.0) frac = nf;
        }
        CHECK(!dma_won && frac < 0.99, "1st fast-DMA observation must not immediately shut off CPU");
        // Streak 2 (12 more windows) -> triggers DMA takeover (frac = 1.0) & enters reprobe wait!
        for (int w = 0; w < 12; ++w) {
            cur_ms += 25 * 0.1667;
            cur_jobs += 25;
            double nf = cal.on_window(cur_ms, cur_jobs, frac, nullptr, nullptr, &dma_won, 1);
            if (nf >= 0.0) frac = nf;
        }
        CHECK(dma_won && frac > 0.99 && cal.in_dma_reprobe_wait(),
              "2-streak fast DMA must switch to pcie_frac=1.0 and arm periodic reprobe");

        // Advance 256 windows to trigger A10 reprobe trial, now with fast CPU (45 GB/s -> 44.4 us/job)!
        for (int w = 0; w < 256; ++w) {
            double nf = cal.on_window(cur_ms, cur_jobs, frac);
            if (nf >= 0.0) frac = nf;
        }
        CHECK(!cal.in_dma_reprobe_wait() && frac < 0.99, "A10 reprobe trial must restore hybrid share");
        for (int w = 0; w < 12; ++w) {
            cur_ms += 25 * 0.0444;  // 45 GB/s CPU!
            cur_jobs += 25;
            double nf = cal.on_window(cur_ms, cur_jobs, frac, nullptr, nullptr, &dma_won, 1);
            if (nf >= 0.0) frac = nf;
        }
        CHECK(!dma_won && frac < 0.95 && !cal.in_dma_reprobe_wait(),
              "fast CPU during A10 reprobe must reclaim hybrid share (frac=%.3f)", frac);
    }

    std::printf("  PASS: CostLearner, thermal split, file persistence, and CpuMoeMissPoolCalibrator verified!\n");
    return true;
}

// =================================================================================================
// TEST 7: Cache-Complement Planner + 64 GB RAM / 96 GB VRAM Safety Floor + NUMA First-Touch
// =================================================================================================
bool test_cache_complement_and_numa() {
    std::printf("[Test 7] cache_complement.hpp (96 GB VRAM, 64 GB RAM Q3_K_S + safety floor, dual-socket NUMA)...\n");

    const int64_t n_layers = 32;
    const int64_t n_expert = 64;   // 2,048 total experts
    // Hy4.1 Q3_K_S ~48 GiB experts -> ~24 MiB per expert blob
    const uint64_t blob_bytes = 24ull * 1024ull * 1024ull;
    const std::vector<uint64_t> layer_bb(static_cast<std::size_t>(n_layers), blob_bytes);
    const uint64_t total_expert_bytes = static_cast<uint64_t>(n_layers * n_expert) * blob_bytes;  // 48 GiB

    // 7A. 96 GB PRO 6000 VRAM: 100% experts in VRAM -> 0 B complement, 0 B pinned!
    {
        std::vector<std::pair<int32_t, int32_t>> all_gpu;
        all_gpu.reserve(static_cast<std::size_t>(n_layers * n_expert));
        for (int32_t l = 0; l < n_layers; ++l)
            for (int32_t e = 0; e < n_expert; ++e) all_gpu.push_back({l, e});

        HostRamLimits ram64{};
        ram64.total_ram_bytes = 64ull * kGiB;
        ram64.avail_ram_bytes = 56ull * kGiB;
        ram64.has_engram_file = true;

        BudgetedComplementAssignment asgn;
        std::string err;
        CHECK(build_budgeted_complement_assignment(n_layers, n_expert, layer_bb, all_gpu, {}, ram64,
                                                   nullptr, asgn, err), "96 GB complement failed: %s", err.c_str());
        CHECK(asgn.budget.all_in_vram && asgn.budget.complement_bytes == 0 &&
              asgn.actual_pinned_bytes == 0 && asgn.actual_pageable_bytes == 0 && asgn.actual_ssd_bytes == 0 &&
              asgn.vram_count == n_layers * n_expert,
              "96 GB VRAM must pin ZERO host RAM (pinned=%llu)", static_cast<unsigned long long>(asgn.actual_pinned_bytes));
    }

    // 7B. 64 GB RAM + 32 GB RTX 5090 (24 GiB experts in VRAM -> 24 GiB complement): fits 100% in RAM, 0 SSD spill!
    {
        std::vector<std::pair<int32_t, int32_t>> gpu_half;
        for (int32_t l = 0; l < n_layers; ++l)
            for (int32_t e = 0; e < n_expert / 2; ++e) gpu_half.push_back({l, e});

        HostRamLimits ram64{};
        ram64.total_ram_bytes = 64ull * kGiB;
        ram64.avail_ram_bytes = 56ull * kGiB;
        ram64.is_windows = false;
        ram64.has_engram_file = true;

        BudgetedComplementAssignment asgn;
        std::string err;
        CHECK(build_budgeted_complement_assignment(n_layers, n_expert, layer_bb, gpu_half, {}, ram64,
                                                   nullptr, asgn, err), "64GB+32GB plan failed: %s", err.c_str());
        CHECK(asgn.budget.complement_bytes == total_expert_bytes / 2 &&
              asgn.budget.fits_in_ram && asgn.actual_ssd_bytes == 0 &&
              asgn.actual_pinned_bytes == total_expert_bytes / 2 &&
              asgn.budget.safety_floor_bytes >= 14ull * kGiB,
              "64GB+32GB Q3_K_S must fit 100%% in pinned RAM with 0 SSD spill and >=14 GiB floor!");
    }

    // 7C. 64 GB Windows RAM + 12 GB RTX 5070 (4 GiB in VRAM -> 44 GiB complement):
    // Respects Windows pin ceiling + safety floor, ranks by heat density, spills ONLY coldest tail to SsdExpertStore!
    {
        std::vector<std::pair<int32_t, int32_t>> gpu_small;
        for (int32_t l = 0; l < n_layers; ++l)
            for (int32_t e = 0; e < 5; ++e) gpu_small.push_back({l, e});  // 160 experts = 3.75 GiB in VRAM

        std::vector<float> heat(static_cast<std::size_t>(n_layers * n_expert), 1.0f);
        for (std::size_t i = 0; i < heat.size(); ++i) heat[i] = static_cast<float>(heat.size() - i);

        HostRamLimits win64{};
        win64.total_ram_bytes = 64ull * kGiB;
        win64.avail_ram_bytes = 52ull * kGiB;
        win64.commit_avail_bytes = 50ull * kGiB;
        win64.memlock_limit_bytes = 32ull * kGiB;
        win64.is_windows = true;
        win64.has_engram_file = true;

        BudgetedComplementAssignment asgn;
        std::string err;
        CHECK(build_budgeted_complement_assignment(n_layers, n_expert, layer_bb, gpu_small, {}, win64,
                                                   &heat, asgn, err), "64GB Win + 12GB GPU failed: %s", err.c_str());
        CHECK(asgn.actual_pinned_bytes <= 32ull * kGiB, "exceeded memlock cap");
        CHECK(asgn.actual_pinned_bytes + asgn.actual_pageable_bytes <= asgn.budget.safe_host_budget,
              "exceeded host safety floor!");
        CHECK(asgn.actual_pageable_bytes > 0 && asgn.actual_ssd_bytes > 0,
              "expected tiered pinned + pageable + cold SSD spill");
        // Verify heat ordering: minimum pinned heat >= maximum pageable heat >= maximum SSD heat
        float min_pin = 1e30f, max_page = -1.0f, min_page = 1e30f, max_ssd = -1.0f;
        for (std::size_t i = 0; i < asgn.tier.size(); ++i) {
            if (asgn.tier[i] == ExpertPlacementTier::HostPinned) min_pin = std::min(min_pin, heat[i]);
            if (asgn.tier[i] == ExpertPlacementTier::HostPageable) {
                max_page = std::max(max_page, heat[i]);
                min_page = std::min(min_page, heat[i]);
            }
            if (asgn.tier[i] == ExpertPlacementTier::SsdStore) max_ssd = std::max(max_ssd, heat[i]);
        }
        CHECK(min_pin >= max_page && min_page >= max_ssd,
              "heat-density tier ordering violated: min_pin=%.1f max_page=%.1f min_page=%.1f max_ssd=%.1f",
              min_pin, max_page, min_page, max_ssd);
        std::printf("  PASS: 64 GB Win + 12 GB GPU tiered split: VRAM=%lld, Pinned=%lld (%.1f GiB), Pageable=%lld (%.1f GiB), SSD=%lld (%.1f GiB)\n",
                    static_cast<long long>(asgn.vram_count),
                    static_cast<long long>(asgn.pinned_count), static_cast<double>(asgn.actual_pinned_bytes) / kGiB,
                    static_cast<long long>(asgn.pageable_count), static_cast<double>(asgn.actual_pageable_bytes) / kGiB,
                    static_cast<long long>(asgn.ssd_count), static_cast<double>(asgn.actual_ssd_bytes) / kGiB);
    }

    // 7D. Overlap rejection, O(1) exchange, and dual-socket NUMA page-disjoint slicing + live touch_range
    {
        std::vector<uint64_t> offsets;
        uint64_t bytes = 0;
        std::string err;
        // Multi-GPU overlap must fail
        CHECK(!make_cache_complement_plan(2, 4, {65536, 65536}, {{0, 1}}, {{0, 1}}, offsets, bytes, err),
              "overlapping primary & additional GPU pairs must fail");
        CHECK(make_cache_complement_plan(2, 4, {65536, 65536}, {{0, 0}}, {{1, 3}}, offsets, bytes, err),
              "valid 2-GPU complement failed: %s", err.c_str());
        CHECK(bytes == 6ull * 65536ull && offsets[0] == kNoCacheComplement && offsets[7] == kNoCacheComplement,
              "complement byte count mismatch");
        // O(1) swap: promote (0, 1) to VRAM, evict (0, 0) into (0, 1)'s former host slot
        const uint64_t slot_off = offsets[1];
        CHECK(exchange_cache_complement(offsets, 1, 0) && offsets[1] == kNoCacheComplement && offsets[0] == slot_off,
              "exchange_cache_complement failed");
        const uint8_t dummy_host[16] = {}, dummy_fb[16] = {};
        CHECK(cache_complement_blob_or_fallback(0, offsets, dummy_host, dummy_fb) == dummy_host + slot_off, "host lookup wrong");
        CHECK(cache_complement_blob_or_fallback(1, offsets, dummy_host, dummy_fb) == dummy_fb, "fallback lookup wrong");

        // Synthetic 2-socket NUMA placement: verify ZERO page overlap between node 0 and node 1!
        std::vector<NumaNodeInfo> nodes2(2);
        nodes2[0].node_id = 0; nodes2[0].toucher_cpu = 0;
        nodes2[1].node_id = 1; nodes2[1].toucher_cpu = 0;  // keep cpu 0 valid on single-socket test hosts
#if defined(_WIN32)
        nodes2[0].win_group = 0; nodes2[0].win_mask = 1ull;
        nodes2[1].win_group = 0; nodes2[1].win_mask = 1ull;
#endif
        const std::vector<uint64_t> roles = {20480, 20480, 24576, 20480, 20480, 24576};  // sum = 65536 per layer
        NumaComplementPlacer placer;
        CHECK(placer.init(offsets, 4, roles, nodes2) && placer.active() && placer.num_nodes() == 2,
              "NumaComplementPlacer init failed");
        const auto& r0 = placer.node_plan(0).ranges;
        const auto& r1 = placer.node_plan(1).ranges;
        CHECK(!r0.empty() && !r1.empty(), "empty NUMA ranges");
        for (const auto& a : r0) {
            CHECK((a.first & (kPageBytes - 1)) == 0 && (a.second & (kPageBytes - 1)) == 0, "unaligned node 0 range");
            for (const auto& b : r1) {
                CHECK(a.second <= b.first || b.second <= a.first, "NUMA node 0 and node 1 share a 4 KiB page!");
            }
        }
        std::vector<uint8_t> arena(static_cast<std::size_t>(bytes), 0xAAu);
        CHECK(placer.touch_range(arena.data(), 0, bytes), "live touch_range failed");
        // Check probed host NUMA topology works without crash
        const auto real_nodes = probe_host_numa_nodes();
        CHECK(!real_nodes.empty(), "probe_host_numa_nodes returned empty");
        std::printf("  PASS: 96 GB VRAM=0B pinned, NUMA page-disjoint=OK, probed_host_numa_nodes=%zu!\n", real_nodes.size());
    }
    return true;
}

}  // namespace

int main() {
    std::printf("=== Hy4.1-Flash CUDA/Host Rewrite #6 + A9 Exhaustive Test Suite ===\n");
    if (!test_fused_gu_cpu_parity()) return 1;
    if (!bench_fused_gu_cpu()) return 1;
    if (!test_neon_ext_module()) return 1;
    if (!test_dfly_tree()) return 1;
    if (!test_suffix_sam()) return 1;
    if (!test_cost_learner_and_calibrator()) return 1;
    if (!test_cache_complement_and_numa()) return 1;
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("=== ALL 7 SUITES PASSED (0 FAILURES) ===\n");
    return 0;
}
