// engine/src/core/e12_decode_test.cpp - Exhaustive adversarial CPU test suite for E12-DECODE v4.
//
// Pure C++17 (no GPU headers) testing every numerical, IEEE-754, 1,024-bin histogram,
// ReLU-selective asymmetric bound, INT8 + FP16 shadow, HOST_FP32=0/1/2, multi-query union
// rescore, boundary, tie-breaking, fail-closed, memory-layout, and negative-control invariant of:
//   engine/include/strata/kernels/e12_decode_contract.hpp
#include "strata/kernels/e12_decode_contract.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::e12_decode;

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Bit-exact CPU replica of qsa_select.cu block_topk_kernel.
std::vector<int32_t> stock_block_topk_cpu(const std::vector<float>& scores, int64_t n_kv, int64_t n_bid,
                                          int64_t width) {
    std::vector<int32_t> out;
    if (n_kv <= 0 || width <= 0) return out;
    if (n_kv <= width) {
        out.resize((size_t) n_kv);
        for (int64_t j = 0; j < n_kv; ++j) out[(size_t) j] = (int32_t) j;
        return out;
    }
    const int64_t nb = n_bid + 1;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? kIdxBlock : (int) (n_kv - n_bid * kIdxBlock); };

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        int hist[256] = {};
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = 0; b < nb; ++b) {
            const int w = weight(b);
            if (w <= 0) continue;
            const uint32_t k = order_key_f32(scores[(size_t) b]);
            if ((k & hi_mask) == (prefix & hi_mask)) hist[(k >> shift) & 255u] += w;
        }
        int cum = above, d = 255;
        for (; d > 0; --d) {
            if (cum + hist[d] >= width) break;
            cum += hist[d];
        }
        prefix |= static_cast<uint32_t>(d) << shift;
        above = cum;
    }
    const uint32_t thr = prefix;
    int64_t eq_left = width - above;
    out.reserve((size_t) width);
    for (int64_t b = 0; b < nb; ++b) {
        const int w = weight(b);
        if (w <= 0) continue;
        const uint32_t k = order_key_f32(scores[(size_t) b]);
        int take = 0;
        if (k > thr) {
            take = w;
        } else if (k == thr && eq_left > 0) {
            take = (int) (static_cast<int64_t>(w) < eq_left ? static_cast<int64_t>(w) : eq_left);
            eq_left -= take;
        }
        for (int c = 0; c < take; ++c) out.push_back((int32_t) (b * kIdxBlock + c));
    }
    return out;
}

struct E12ShadowData {
    int mode = kE12ModeInt8;
    std::vector<int8_t> q8;
    std::vector<uint16_t> f16;
    std::vector<uint32_t> meta;
};

E12ShadowData quantize_all(const std::vector<float>& pooled, int64_t n_blocks, int mode) {
    E12ShadowData sh{};
    sh.mode = mode;
    sh.meta.assign((size_t) n_blocks, 0u);
    if (mode == kE12ModeFp16) {
        sh.f16.assign((size_t) n_blocks * kIdxDim, 0u);
        for (int64_t b = 0; b < n_blocks; ++b) {
            sh.meta[(size_t) b] = quantize_row_fp16_host(pooled.data() + (size_t) b * kIdxDim,
                                                         sh.f16.data() + (size_t) b * kIdxDim);
        }
    } else {
        sh.q8.assign((size_t) n_blocks * kIdxDim, 0);
        for (int64_t b = 0; b < n_blocks; ++b) {
            sh.meta[(size_t) b] = quantize_row_host(pooled.data() + (size_t) b * kIdxDim,
                                                    sh.q8.data() + (size_t) b * kIdxDim);
        }
    }
    return sh;
}

struct E12SimStats {
    int ambig_cnt = 0;
    int full_rescore = 0;
    int exact_done = 0;
    int enclosure_violations = 0;
    float t_lo = 0.0f;
    float t_hi = 0.0f;
};

struct E12SimResult {
    std::vector<float> scores;
    std::vector<int32_t> ids;
    E12SimStats stats;
};

// Exact CPU model of the v4 2-kernel pipeline (e12_decode_pass1_hist_kernel + e12_decode_band_rescore_kernel).
E12SimResult run_e12_v4_pipeline_cpu(const std::vector<float>& pooled, const std::vector<float>& dead,
                                     const E12ShadowData& sh, const std::vector<float>& q_idx,
                                     int64_t n_kv, int64_t n_bid, int64_t width, int64_t min_blocks,
                                     bool is_host, bool force_zero_eps_neg_ctrl = false,
                                     bool force_fail_flag = false) {
    E12SimResult res{};
    const int64_t nb = n_bid + 1;
    res.scores.assign((size_t) nb, 0.0f);
    std::vector<uint32_t> bounds((size_t) nb, kBoundsFailClosed);

    const bool ex = (n_kv <= 0 || width <= 0 || n_kv <= width || n_bid < 0 || (!is_host && n_bid < min_blocks));
    if (ex) {
        res.stats.exact_done = 1;
        for (int64_t b = 0; b < nb; ++b) {
            const float* key = (b == n_bid) ? dead.data() : (pooled.data() + (size_t) b * kIdxDim);
            float sc = exact_fp32_score_host(key, q_idx.data());
            if (b == n_bid && n_kv % kIdxBlock != 0) sc += 1e9f;
            res.scores[(size_t) b] = sc;
        }
        res.ids = stock_block_topk_cpu(res.scores, n_kv, n_bid, width);
        return res;
    }

    // Kernel 1: Pass-1 shadow scores + ReLU-selective asymmetric bounds + 1,024-bin SMEM histograms
    const bool is_fp16 = (sh.mode == kE12ModeFp16);
    float qhn[kIdxHeads] = {};
    const bool q_ok = q_head_norms_host(q_idx.data(), is_fp16 ? kMaxSafeQNormFp16 : kMaxSafeQNormScale, qhn);
    E12QueryHist qhist{};
    std::memset(&qhist, 0, sizeof(qhist));
    if (!q_ok || force_fail_flag) qhist.fail = 1;

    for (int64_t b = 0; b < n_bid; ++b) {
        float s1 = 0.0f;
        uint32_t bd = kBoundsFailClosed;
        bool ok = false;
        if (is_fp16) {
            ok = pass1_score_and_bounds_fp16_host(sh.f16.data() + (size_t) b * kIdxDim, sh.meta[(size_t) b],
                                                  q_idx.data(), qhn, q_ok, s1, bd);
        } else {
            ok = pass1_score_and_bounds_int8_host(sh.q8.data() + (size_t) b * kIdxDim, sh.meta[(size_t) b],
                                                  q_idx.data(), qhn, q_ok, s1, bd);
        }
        if (force_zero_eps_neg_ctrl && is_finite_f32(s1) && s1 >= 0.0f) {
            const uint16_t lo16 = pack_bf16_rd_nonneg(s1);
            const uint16_t hi16 = pack_bf16_ru_f32(s1);
            bd = pack_bounds_bf16(lo16, hi16);
            ok = true;
        }
        res.scores[(size_t) b] = s1;
        bounds[(size_t) b] = bd;
        if (ok) {
            const float lo_b = unpack_bf16(bounds_lo_bf16(bd));
            const float hi_b = unpack_bf16(bounds_hi_bf16(bd));
            qhist.hist_lo[hist_bin_of(lo_b)] += kIdxBlock;
            qhist.hist_hi[hist_bin_of(hi_b)] += kIdxBlock;
            const float s_true = exact_fp32_score_host(pooled.data() + (size_t) b * kIdxDim, q_idx.data());
            if (!is_finite_f32(s_true) || s_true < lo_b || s_true > hi_b) {
                ++res.stats.enclosure_violations;
            }
        } else {
            qhist.fail = 1;
        }
    }

    // Tail block b == n_bid scored exact from dead + binned directly into histogram
    {
        float sc = exact_fp32_score_host(dead.data(), q_idx.data());
        if (n_kv % kIdxBlock != 0) sc += 1e9f;
        res.scores[(size_t) n_bid] = sc;
        const int w_tail = (int) (n_kv - n_bid * kIdxBlock);
        if (w_tail > 0) {
            if (is_finite_f32(sc) && sc >= 0.0f) {
                const int bin = hist_bin_of(sc);
                qhist.hist_lo[bin] += w_tail;
                qhist.hist_hi[bin] += w_tail;
            } else {
                qhist.fail = 1;
            }
        }
    }

    // Kernel 2: Parallel histogram band scan + unbounded warp-ballot FP32 rescore
    float t_lo = 0.0f, t_hi = bits_to_float(0x7f7fffffu);
    bool full = (qhist.fail != 0);
    if (!full) {
        if (!histogram_band_host(qhist.hist_lo, qhist.hist_hi, (int) width, t_lo, t_hi)) {
            full = true;
        } else {
            res.stats.t_lo = t_lo;
            res.stats.t_hi = t_hi;
        }
    }
    res.stats.full_rescore = full ? 1 : 0;
    for (int64_t b = 0; b < n_bid; ++b) {
        bool amb = full;
        if (!amb) {
            const BlockClass bc = classify_bounds_host(bounds[(size_t) b], t_lo, t_hi);
            amb = (bc == BlockClass::kAmbiguous || bc == BlockClass::kFailClosed);
        }
        if (amb) {
            if (!full) ++res.stats.ambig_cnt;
            res.scores[(size_t) b] = exact_fp32_score_host(pooled.data() + (size_t) b * kIdxDim, q_idx.data());
        }
    }
    res.ids = stock_block_topk_cpu(res.scores, n_kv, n_bid, width);
    return res;
}

std::vector<int32_t> run_stock_oracle_cpu(const std::vector<float>& pooled, const std::vector<float>& dead,
                                          const std::vector<float>& q_idx, int64_t n_kv, int64_t n_bid,
                                          int64_t width) {
    const int64_t nb = n_bid + 1;
    std::vector<float> scores((size_t) nb, 0.0f);
    for (int64_t b = 0; b < nb; ++b) {
        const float* key = (b == n_bid) ? dead.data() : (pooled.data() + (size_t) b * kIdxDim);
        float sc = exact_fp32_score_host(key, q_idx.data());
        if (b == n_bid && n_kv % kIdxBlock != 0) sc += 1e9f;
        scores[(size_t) b] = sc;
    }
    return stock_block_topk_cpu(scores, n_kv, n_bid, width);
}

void test_env_parsers_vram_and_layout() {
    std::printf("1. env parsers (mode 0/1/2, host_fp32 0/1/2), UD-Q6_K_XL VRAM math, and scratch layout\n");
    check(!parse_bool_env(nullptr), "parse_bool_env(nullptr) == false");
    check(!parse_bool_env(""), "parse_bool_env(\"\") == false");
    check(!parse_bool_env("0"), "parse_bool_env(\"0\") == false");
    check(!parse_bool_env("2"), "parse_bool_env(\"2\") == false");
    check(!parse_bool_env("-1"), "parse_bool_env(\"-1\") == false");
    check(!parse_bool_env("01"), "parse_bool_env(\"01\") == false");
    check(!parse_bool_env("1 "), "parse_bool_env(\"1 \") == false");
    check(!parse_bool_env("true"), "parse_bool_env(\"true\") == false");
    check(parse_bool_env("1"), "parse_bool_env(\"1\") == true");

    check(parse_e12_mode_env(nullptr) == kE12ModeOff, "e12_mode(nullptr) == 0");
    check(parse_e12_mode_env("") == kE12ModeOff, "e12_mode(\"\") == 0");
    check(parse_e12_mode_env("0") == kE12ModeOff, "e12_mode(\"0\") == 0");
    check(parse_e12_mode_env("1") == kE12ModeInt8, "e12_mode(\"1\") == 1 (INT8)");
    check(parse_e12_mode_env("2") == kE12ModeFp16, "e12_mode(\"2\") == 2 (FP16)");
    check(parse_e12_mode_env("3") == kE12ModeOff, "e12_mode(\"3\") -> fail-closed 0");
    check(parse_e12_mode_env("12") == kE12ModeOff, "e12_mode(\"12\") -> fail-closed 0");
    check(parse_e12_mode_env("2 ") == kE12ModeOff, "e12_mode(\"2 \") -> fail-closed 0");

    check(parse_host_fp32_mode_env(nullptr) == kHostFp32Off, "host_fp32(nullptr) == 0");
    check(parse_host_fp32_mode_env("0") == kHostFp32Off, "host_fp32(\"0\") == 0");
    check(parse_host_fp32_mode_env("1") == kHostFp32All, "host_fp32(\"1\") == 1 (all)");
    check(parse_host_fp32_mode_env("2") == kHostFp32SlotsOnly, "host_fp32(\"2\") == 2 (slots-only)");
    check(parse_host_fp32_mode_env("3") == kHostFp32Off, "host_fp32(\"3\") -> fail-closed 0");
    check(parse_host_fp32_mode_env("20") == kHostFp32Off, "host_fp32(\"20\") -> fail-closed 0");

    check(!e12_decode_host_fp32_for_mode(kHostFp32Off, false) && !e12_decode_host_fp32_for_mode(kHostFp32Off, true),
          "HOST_FP32=0 keeps both main & slots in VRAM");
    check(e12_decode_host_fp32_for_mode(kHostFp32All, false) && e12_decode_host_fp32_for_mode(kHostFp32All, true),
          "HOST_FP32=1 moves both main & slots to pinned host RAM");
    check(!e12_decode_host_fp32_for_mode(kHostFp32SlotsOnly, false) && e12_decode_host_fp32_for_mode(kHostFp32SlotsOnly, true),
          "HOST_FP32=2 keeps main in VRAM and moves batch slots to pinned host RAM");

    check(e12_decode_shadow_row_bytes(kE12ModeInt8) == 128u, "INT8 shadow row == 128 B");
    check(e12_decode_shadow_row_bytes(kE12ModeFp16) == 256u, "FP16 shadow row == 256 B");

    check(parse_min_blocks_env(nullptr, kHostFp32Off) == kDefaultMinBlocksVram, "min_blocks default VRAM = 4096");
    check(parse_min_blocks_env(nullptr, kHostFp32All) == kDefaultMinBlocksHost, "min_blocks default HOST=1 = 0");
    check(parse_min_blocks_env(nullptr, kHostFp32SlotsOnly) == kDefaultMinBlocksHost, "min_blocks default HOST=2 = 0");
    check(parse_min_blocks_env("-5", false) == kDefaultMinBlocksVram, "min_blocks negative -> default");
    check(parse_min_blocks_env("12x", false) == kDefaultMinBlocksVram, "min_blocks trailing junk -> default");
    check(parse_min_blocks_env("0", false) == 0, "min_blocks \"0\" -> 0");
    check(parse_min_blocks_env("8192", true) == 8192, "min_blocks \"8192\" -> 8192");

    // Exact UD-Q6_K_XL VRAM math (10 QSA layers, main + 8 batch slots = 9 sessions)
    const int64_t rows_64k = 65536 / 4 + 2;
    const int64_t rows_128k = 131072 / 4 + 2;
    check(e12_vram_delta_bytes(rows_128k, kE12ModeOff, false) == 0, "default OFF VRAM delta == 0");
    check(e12_vram_delta_bytes(rows_128k, kE12ModeInt8, false) == rows_128k * 132, "INT8 VRAM shadow = +132 B/blk");
    check(e12_vram_delta_bytes(rows_128k, kE12ModeInt8, true) == -rows_128k * 380, "INT8 HOST_FP32 saves 380 B/blk");
    check(e12_vram_delta_bytes(rows_128k, kE12ModeFp16, false) == rows_128k * 260, "FP16 VRAM shadow = +260 B/blk");
    check(e12_vram_delta_bytes(rows_128k, kE12ModeFp16, true) == -rows_128k * 252, "FP16 HOST_FP32 saves 252 B/blk");

    auto total_saved_mib = [](int64_t rows, int mode, int host_mode) {
        const int64_t main_d = e12_vram_delta_bytes(rows, mode, e12_decode_host_fp32_for_mode(host_mode, false));
        const int64_t slot_d = e12_vram_delta_bytes(rows, mode, e12_decode_host_fp32_for_mode(host_mode, true));
        return -double((main_d + 8 * slot_d) * 10) / (1024.0 * 1024.0);
    };
    const double s_64k_i8_h1 = total_saved_mib(rows_64k, kE12ModeInt8, kHostFp32All);
    const double s_64k_i8_h2 = total_saved_mib(rows_64k, kE12ModeInt8, kHostFp32SlotsOnly);
    const double s_64k_f16_h1 = total_saved_mib(rows_64k, kE12ModeFp16, kHostFp32All);
    const double s_64k_f16_h2 = total_saved_mib(rows_64k, kE12ModeFp16, kHostFp32SlotsOnly);
    std::printf("   [VRAM 64K 9-sess] INT8 H=1: +%.1f MiB | INT8 H=2: +%.1f MiB | FP16 H=1: +%.1f MiB | FP16 H=2: +%.1f MiB\n",
                s_64k_i8_h1, s_64k_i8_h2, s_64k_f16_h1, s_64k_f16_h2);
    check(s_64k_i8_h1 > 534.0 && s_64k_i8_h1 < 535.0, "64K INT8 HOST=1 frees ~534.5 MiB");
    check(s_64k_i8_h2 > 454.0 && s_64k_i8_h2 < 455.0, "64K INT8 HOST=2 frees ~454.5 MiB (main keeps 40+10 MiB VRAM)");
    check(s_64k_f16_h1 > 354.0 && s_64k_f16_h1 < 355.0, "64K FP16 HOST=1 frees ~354.4 MiB");
    check(s_64k_f16_h2 > 274.0 && s_64k_f16_h2 < 275.0, "64K FP16 HOST=2 frees ~274.4 MiB (0.0 ms prefill)");

    // Scratch layout alignment & non-overlap
    check(sizeof(E12QueryHist) == 8208u, "sizeof(E12QueryHist) == 8208 B (16B aligned)");
    for (int64_t nq : {1, 4, 8, 16}) {
        for (int64_t mb : {512, 16386, 32770}) {
            const E12ScratchLayout l = e12_scratch_layout(nq, mb);
            check(l.off_bounds == 0, "off_bounds == 0");
            check((l.off_qmode & 255u) == 0 && l.off_qmode >= (uint64_t) nq * (uint64_t) mb * 4u, "off_qmode 256B aligned");
            check((l.off_qhist & 255u) == 0 && l.off_qhist >= l.off_qmode + (uint64_t) nq * 4u, "off_qhist 256B aligned");
            check((l.total_bytes & 255u) == 0 && l.total_bytes >= l.off_qhist + (uint64_t) nq * sizeof(E12QueryHist),
                  "total_bytes 256B aligned");
        }
    }
    check(e12_decode_scratch_bytes(0, 32770) == 0 && e12_decode_scratch_bytes(8, 0) == 0, "zero scratch for empty dims");
}

void test_ieee754_and_histogram_primitives() {
    std::printf("2. IEEE-754 f16/bf16, directed FP32 rounding, q_head_norms, and 1,024-bin histogram\n");
    int f16_bad = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const float f = unpack_f16(static_cast<uint16_t>(h));
        const uint16_t h2 = pack_f16_rn(f);
        const bool is_nan = ((h & 0x7c00u) == 0x7c00u) && ((h & 0x03ffu) != 0u);
        if (is_nan) {
            if ((h2 & 0x7c00u) != 0x7c00u || (h2 & 0x03ffu) == 0u) ++f16_bad;
        } else {
            if (h2 != static_cast<uint16_t>(h)) ++f16_bad;
        }
    }
    check(f16_bad == 0, "all 65536 FP16 patterns round-trip cleanly");

    // bf16_rd_nonneg & bf16_ru_f32
    check(pack_bf16_rd_nonneg(0.0f) == 0u && pack_bf16_rd_nonneg(-0.0f) == 0u && pack_bf16_rd_nonneg(-1.0f) == 0u,
          "bf16_rd_nonneg(<=0) == 0");
    check(pack_bf16_rd_nonneg(std::numeric_limits<float>::quiet_NaN()) == kBf16PosInf, "bf16_rd_nonneg(NaN) -> +Inf");
    check(pack_bf16_rd_nonneg(std::numeric_limits<float>::infinity()) == kBf16PosInf, "bf16_rd_nonneg(+Inf) -> +Inf");
    check(pack_bf16_ru_f32(bits_to_float(0x00000001u)) == kBf16MinNormal, "bf16_ru(min subnormal) -> kBf16MinNormal");
    check(pack_bf16_ru_f32(bits_to_float(0x007fffffu)) == kBf16MinNormal, "bf16_ru(max subnormal) -> kBf16MinNormal");
    check(pack_bf16_ru_f32(-1e-30f) == kBf16PosInf, "bf16_ru(neg) -> +Inf");
    check(pack_bf16_ru_f32(bits_to_float(0x7f7fffffu)) == kBf16PosInf, "bf16_ru(FLT_MAX) -> +Inf");
    for (float x : {1e-37f, 1e-10f, 1.0f, 1.0001f, 3.14159265f, 65504.0f, 1e20f, kBf16Max}) {
        const float rd = unpack_bf16(pack_bf16_rd_nonneg(x));
        const float ru = unpack_bf16(pack_bf16_ru_f32(x));
        check(rd <= x && x <= ru, "bf16_rd(x) <= x <= bf16_ru(x)");
    }

    // Directed rounding (including fsqrt_ru & fmul_ru)
    {
        const float s1 = 100.0f, tiny = 1e-7f;
        check(fsub_rd(s1, tiny) < s1 && fadd_ru(s1, tiny) > s1, "fsub_rd / fadd_ru catch sub-0.5-ulp perturbations");
        check(fadd_rd(s1, -tiny) < s1, "fadd_rd catches sub-0.5-ulp negative add");
        check(static_cast<double>(fmul_ru(1.0000001f, 1.0000001f)) >= 1.0000001 * 1.0000001, "fmul_ru sound");
        check(static_cast<double>(fsqrt_ru(2.0f)) >= std::sqrt(2.0), "fsqrt_ru(2) >= sqrt(2)");
        const float sq_tiny = fmul_ru(1e-25f, 1e-25f);
        check(sq_tiny > 0.0f && fsqrt_ru(sq_tiny) >= 1e-25f, "fmul_ru/fsqrt_ru preserve tiny normal lower-bound");
    }

    // 1,024-bin histogram monotonicity & exact enclosure over 100,000+ values
    {
        std::mt19937 rng(424242u);
        std::uniform_int_distribution<uint32_t> u32(0u, 0x7f7fffffu);
        int bad_hist = 0;
        for (int b = 0; b + 1 < kHistBins; ++b) {
            if (!(hist_bin_floor(b) <= hist_bin_ceil(b) && hist_bin_ceil(b) < hist_bin_floor(b + 1))) ++bad_hist;
        }
        for (float edge : {0.0f, -0.0f, bits_to_float(1u), 1e-30f, 1e-5f, 2.44140625e-4f, 1.0f, 100.5f,
                           524288.0f, 1e9f, bits_to_float(0x7f7fffffu)}) {
            const int b = hist_bin_of(edge);
            if (b < 0 || b >= kHistBins || hist_bin_floor(b) > edge || edge > hist_bin_ceil(b)) ++bad_hist;
        }
        float prev = 0.0f;
        int prev_b = hist_bin_of(prev);
        std::vector<float> vals;
        vals.reserve(100000);
        for (int i = 0; i < 100000; ++i) vals.push_back(bits_to_float(u32(rng)));
        std::sort(vals.begin(), vals.end());
        for (float v : vals) {
            const int b = hist_bin_of(v);
            if (b < prev_b || b < 0 || b >= kHistBins || hist_bin_floor(b) > v || v > hist_bin_ceil(b)) ++bad_hist;
            prev_b = b;
        }
        check(bad_hist == 0, "1,024-bin histogram monotone and strictly enclosing across 100,000+ floats");
    }

    // Pure FP32 directed-rounding q_head_norms_host >= binary64 exact norm
    {
        std::mt19937 rng(13579u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        int norm_bad = 0;
        std::vector<float> q(kIdxHeads * kIdxDim);
        for (int trial = 0; trial < 2000; ++trial) {
            const float scale = (trial == 0) ? 1e-25f : (trial == 1 ? 1e15f : std::pow(10.0f, (trial % 13) - 6.0f));
            for (float& x : q) x = nd(rng) * scale;
            float qhn[kIdxHeads] = {};
            const bool ok = q_head_norms_host(q.data(), kMaxSafeQNormFp16, qhn);
            if (!ok) { ++norm_bad; continue; }
            for (int h = 0; h < kIdxHeads; ++h) {
                double s2 = 0.0;
                for (int d = 0; d < kIdxDim; ++d) {
                    const double v = static_cast<double>(q[(size_t) h * kIdxDim + d]);
                    s2 += v * v;
                }
                if (static_cast<double>(qhn[h]) < std::sqrt(s2)) ++norm_bad;
            }
        }
        check(norm_bad == 0, "q_head_norms_host >= binary64 true norm across 2,000 random/extreme vectors");

        // Overflowing query (q_d = 1e20f -> q_d^2 = 1e40 > FLT_MAX) MUST return q_ok == false
        std::fill(q.begin(), q.end(), 0.0f);
        q[0] = 1e20f;
        float qhn_ov[kIdxHeads] = {};
        check(!q_head_norms_host(q.data(), kMaxSafeQNormFp16, qhn_ov), "q_head_norms_host(1e20f) fails closed");
    }
}

void test_boundaries_realistic_and_outliers() {
    std::printf("3. nkv%%4 boundaries, 128K realistic, multi-query union, and Real-Outlier INT8 vs FP16 benchmark\n");
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    const int64_t width = 2048;

    // 3A: nkv % 4 = {0,1,2,3} for BOTH INT8 and FP16
    for (int mode : {kE12ModeInt8, kE12ModeFp16}) {
        for (int64_t n_kv : {1, 4, 2047, 2048, 2049, 2050, 2051, 2052, 8192, 8193, 8194, 8195}) {
            const int64_t n_bid = n_kv / kIdxBlock;
            const int64_t nb = n_bid + 1;
            std::vector<float> pooled((size_t) nb * kIdxDim);
            std::vector<float> dead(kIdxDim);
            std::vector<float> q_idx(kIdxHeads * kIdxDim);
            for (float& x : pooled) x = norm(rng);
    // Inject 10x outlier channels so INT8 quantization error exceeds histogram bin width if bounds are collapsed
    for (int64_t b = 0; b <= n_bid; ++b) {
        pooled[(size_t) b * kIdxDim + 0] *= 10.0f;
        pooled[(size_t) b * kIdxDim + 1] *= 10.0f;
    }
            for (float& x : dead) x = norm(rng);
            for (float& x : q_idx) x = norm(rng);
            const auto sh = quantize_all(pooled, nb, mode);
            const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got.stats.enclosure_violations == 0, "nkv boundary: 0 enclosure violations");
            check(got.ids == oracle, "nkv boundary: bit-exact selected IDs");
        }
    }

    // 3B: Real-Outlier Heavy-Tail LLM Channel Benchmark (5x outlier channels, N=9,216 (36K) & N=32,768 (128K))
    for (int64_t n_bid : {9216, 32768}) {
        const int64_t n_kv = n_bid * kIdxBlock + 3;
        std::vector<float> pooled((size_t) (n_bid + 1) * kIdxDim);
        std::vector<float> dead(kIdxDim);
        std::vector<float> q_idx(kIdxHeads * kIdxDim);
        for (float& x : q_idx) x = norm(rng);
        for (float& x : dead) x = norm(rng);
        // Inject 4 persistent 5x LLM outlier channels (dims 7, 31, 63, 95) + realistic topic spikes
        for (int64_t b = 0; b <= n_bid; ++b) {
            float* kb = pooled.data() + (size_t) b * kIdxDim;
            const bool hot = (b % 64 == 0);
            for (int d = 0; d < kIdxDim; ++d) {
                float v = norm(rng) * 0.5f + (hot ? 0.45f * q_idx[d] : 0.0f);
                if (d == 7 || d == 31 || d == 63 || d == 95) v *= 5.0f;
                kb[d] = v;
            }
        }
        const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);
        const auto sh_i8 = quantize_all(pooled, n_bid + 1, kE12ModeInt8);
        const auto sh_f16 = quantize_all(pooled, n_bid + 1, kE12ModeFp16);
        const auto got_i8 = run_e12_v4_pipeline_cpu(pooled, dead, sh_i8, q_idx, n_kv, n_bid, width, 4096, false);
        const auto got_f16 = run_e12_v4_pipeline_cpu(pooled, dead, sh_f16, q_idx, n_kv, n_bid, width, 4096, false);
        const double pct_i8 = 100.0 * double(got_i8.stats.ambig_cnt) / double(n_bid);
        const double pct_f16 = 100.0 * double(got_f16.stats.ambig_cnt) / double(n_bid);
        std::printf("   [Real-Outlier %lldK] n_bid=%lld | INT8 ambig=%d (%.2f%%) | FP16 ambig=%d (%.2f%%) | 0-ULP=%d/%d\n",
                    (long long) (n_bid * 4 / 1024), (long long) n_bid,
                    got_i8.stats.ambig_cnt, pct_i8, got_f16.stats.ambig_cnt, pct_f16,
                    int(got_i8.ids == oracle), int(got_f16.ids == oracle));
        check(got_i8.stats.enclosure_violations == 0 && got_i8.stats.full_rescore == 0 && got_i8.ids == oracle,
              "real-outlier INT8: 0 violations, no fallback, exact 0-ULP");
        check(got_f16.stats.enclosure_violations == 0 && got_f16.stats.full_rescore == 0 && got_f16.ids == oracle,
              "real-outlier FP16: 0 violations, no fallback, exact 0-ULP");
        check(pct_f16 < 1.0 && got_f16.stats.ambig_cnt * 4 < got_i8.stats.ambig_cnt,
              "real-outlier FP16 ambig < 1.0% and >4x tighter than INT8");
    }

    // 3C: Multi-query slot-union rescore (ntok = 4 correlated queries on same pooled table)
    {
        const int64_t n_bid = 4096;
        const int64_t n_kv = n_bid * kIdxBlock + 1;
        std::vector<float> pooled((size_t) (n_bid + 1) * kIdxDim);
        std::vector<float> dead(kIdxDim);
        for (float& x : pooled) x = norm(rng) * 0.6f;
        for (float& x : dead) x = norm(rng) * 0.6f;
        const auto sh_f16 = quantize_all(pooled, n_bid + 1, kE12ModeFp16);

        std::vector<float> q0(kIdxHeads * kIdxDim);
        for (float& x : q0) x = norm(rng);
        std::vector<std::vector<float>> qs(4, q0);
        for (int t = 1; t < 4; ++t) {
            for (float& x : qs[(size_t) t]) x += 0.05f * norm(rng);
        }
        std::vector<uint8_t> union_mask((size_t) n_bid, 0u);
        int sum_indiv = 0;
        for (int t = 0; t < 4; ++t) {
            const auto oracle = run_stock_oracle_cpu(pooled, dead, qs[(size_t) t], n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh_f16, qs[(size_t) t], n_kv, n_bid, width, 0, true);
            check(got.ids == oracle && got.stats.enclosure_violations == 0, "slot-union query t: 0-ULP");
            sum_indiv += got.stats.ambig_cnt;
            // Re-classify to measure union key-load deduplication
            float qhn[kIdxHeads] = {};
            const bool qok = q_head_norms_host(qs[(size_t) t].data(), kMaxSafeQNormFp16, qhn);
            for (int64_t b = 0; b < n_bid; ++b) {
                float s1 = 0.0f; uint32_t bd = kBoundsFailClosed;
                pass1_score_and_bounds_fp16_host(sh_f16.f16.data() + (size_t) b * kIdxDim, sh_f16.meta[(size_t) b],
                                                 qs[(size_t) t].data(), qhn, qok, s1, bd);
                if (classify_bounds_host(bd, got.stats.t_lo, got.stats.t_hi) == BlockClass::kAmbiguous) {
                    union_mask[(size_t) b] = 1u;
                }
            }
        }
        int union_cnt = 0;
        for (uint8_t m : union_mask) union_cnt += m;
        check(union_cnt > 0 && union_cnt < sum_indiv, "slot-union deduplicates FP32 key loads across correlated queries");
    }
}

void test_adversarial_edge_cases() {
    std::printf("4. adversarial ties (>4096 zero-cliff!), NaN/Inf, subnormals, overflow, fail-closed (INT8 & FP16)\n");
    std::mt19937 rng(991122u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    const int64_t width = 2048;
    const int64_t n_bid = 4096;
    const int64_t n_kv = n_bid * kIdxBlock + 2;

    std::vector<float> base_pooled((size_t) (n_bid + 1) * kIdxDim);
    std::vector<float> dead(kIdxDim);
    std::vector<float> q_idx(kIdxHeads * kIdxDim);
    for (float& x : base_pooled) x = norm(rng);
    for (float& x : dead) x = norm(rng);
    for (float& x : q_idx) x = norm(rng);

    for (int mode : {kE12ModeInt8, kE12ModeFp16}) {
        // 4A: 600 exact ties right at cutoff threshold
        {
            auto pooled = base_pooled;
            std::vector<float> tie_key(kIdxDim);
            for (int d = 0; d < kIdxDim; ++d) tie_key[d] = 0.25f * q_idx[d];
            for (int64_t b = 100; b < 700; ++b)
                std::memcpy(pooled.data() + (size_t) b * kIdxDim, tie_key.data(), kIdxDim * sizeof(float));
            for (int64_t b = 0; b < 100; ++b)
                for (int d = 0; d < kIdxDim; ++d) pooled[(size_t) b * kIdxDim + d] = 2.0f * q_idx[d];
            const auto sh = quantize_all(pooled, n_bid + 1, mode);
            const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got.stats.enclosure_violations == 0 && got.ids == oracle, "600 exact ties: bit-exact lowest-index");
        }

        // 4B: 5,000 exact ties (> old kMaxAmbig=4096!) -> ZERO overflow cliff, rescored cleanly with full_rescore=0!
        {
            const int64_t big_nbid = 6000;
            const int64_t big_nkv = big_nbid * kIdxBlock;
            std::vector<float> pooled((size_t) (big_nbid + 1) * kIdxDim);
            for (int64_t b = 0; b <= big_nbid; ++b)
                for (int d = 0; d < kIdxDim; ++d)
                    pooled[(size_t) b * kIdxDim + d] = (b < 5000) ? (0.3f * q_idx[d]) : (-0.5f * q_idx[d]);
            const auto sh = quantize_all(pooled, big_nbid + 1, mode);
            const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, big_nkv, big_nbid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, big_nkv, big_nbid, width, 0, true);
            check(got.stats.full_rescore == 0 && got.stats.ambig_cnt >= 5000,
                  "5000 ties: zero kMaxAmbig overflow cliff (unbounded warp-ballot rescore)");
            check(got.ids == oracle, "5000 ties: exact 0-ULP");
        }

        // 4C: Zero-norm, -0.0f, subnormal-only rows (FTZ-immune!), and zero query
        {
            auto pooled = base_pooled;
            for (int d = 0; d < kIdxDim; ++d) pooled[10 * kIdxDim + d] = 0.0f;
            for (int d = 0; d < kIdxDim; ++d) pooled[11 * kIdxDim + d] = -0.0f;
            for (int d = 0; d < kIdxDim; ++d) pooled[12 * kIdxDim + d] = 0.0f;
            pooled[12 * kIdxDim + 0] = bits_to_float(0x00000001u);   // smallest positive subnormal
            pooled[12 * kIdxDim + 7] = bits_to_float(0x80400000u);   // negative subnormal
            const auto sh = quantize_all(pooled, n_bid + 1, mode);
            check(sh.meta[10] == 0u && sh.meta[11] == 0u, "zero/-0.0 rows quantize to meta=0");
            check(sh.meta[12] == kMetaFailClosed, "subnormal-only key row -> kMetaFailClosed (FTZ-immune)");
            const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got.stats.full_rescore == 1 && got.ids == oracle, "subnormal key row -> full_rescore 0-ULP");

            std::vector<float> zero_q(kIdxHeads * kIdxDim, 0.0f);
            const auto sh2 = quantize_all(base_pooled, n_bid + 1, mode);
            const auto oracle_zq = run_stock_oracle_cpu(base_pooled, dead, zero_q, n_kv, n_bid, width);
            const auto got_zq = run_e12_v4_pipeline_cpu(base_pooled, dead, sh2, zero_q, n_kv, n_bid, width, 0, true);
            check(got_zq.ids == oracle_zq, "zero query: exact 0-ULP");
        }

        // 4D: NaN, +Inf, -Inf, and >max range in key, query, OR tail dead block
        const float too_big = (mode == kE12ModeFp16) ? 65520.0f : (kMaxAbsKey * 2.0f);
        for (float bad_val : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), too_big}) {
            auto pooled = base_pooled;
            pooled[777 * kIdxDim + 13] = bad_val;
            const auto sh = quantize_all(pooled, n_bid + 1, mode);
            check(sh.meta[777] == kMetaFailClosed, "bad/overflow key -> kMetaFailClosed");
            const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got.stats.full_rescore == 1 && got.ids == oracle, "bad key -> fail-closed 0-ULP");
        }
        for (float bad_q : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), 1e20f}) {
            auto q2 = q_idx;
            q2[2 * kIdxDim + 5] = bad_q;
            const auto sh = quantize_all(base_pooled, n_bid + 1, mode);
            const auto oracle = run_stock_oracle_cpu(base_pooled, dead, q2, n_kv, n_bid, width);
            const auto got = run_e12_v4_pipeline_cpu(base_pooled, dead, sh, q2, n_kv, n_bid, width, 0, true);
            check(got.stats.full_rescore == 1 && got.ids == oracle, "bad/overflow query -> fail-closed 0-ULP");
        }
        {
            auto nan_dead = dead;
            nan_dead[3] = std::numeric_limits<float>::quiet_NaN();
            const auto sh = quantize_all(base_pooled, n_bid + 1, mode);
            const auto oracle_nan = run_stock_oracle_cpu(base_pooled, nan_dead, q_idx, n_kv, n_bid, width);
            const auto got_nan = run_e12_v4_pipeline_cpu(base_pooled, nan_dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got_nan.ids == oracle_nan, "NaN tail block (ReLU-masked) -> exact 0-ULP");

            auto inf_dead = dead;
            inf_dead[3] = (q_idx[3] >= 0.0f) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
            const auto oracle_inf = run_stock_oracle_cpu(base_pooled, inf_dead, q_idx, n_kv, n_bid, width);
            const auto got_inf = run_e12_v4_pipeline_cpu(base_pooled, inf_dead, sh, q_idx, n_kv, n_bid, width, 0, true);
            check(got_inf.stats.full_rescore == 1 && got_inf.ids == oracle_inf, "+Inf tail block -> fail-closed 0-ULP");
        }
    }

    // 4E: Pre-scale head overflow masked by ReLU + exact-FP32 intermediate overflow (INT8)
    {
        std::vector<float> k_big(kIdxDim, 0.0f), q_big(kIdxHeads * kIdxDim, 0.0f);
        const float kv = 127.0f * kF16Max;
        k_big[0] = kv; k_big[1] = kv; k_big[2] = -kv; k_big[3] = -kv;
        q_big[0] = 3.0e31f; q_big[1] = 3.0e31f; q_big[2] = 3.0e31f; q_big[3] = 3.0e31f;
        int8_t q8_row[kIdxDim];
        const uint32_t m = quantize_row_host(k_big.data(), q8_row);
        check(m != kMetaFailClosed, "INT8 overflow fixture valid scale");
        float qhn[kIdxHeads] = {};
        const bool qok = q_head_norms_host(q_big.data(), kMaxSafeQNormScale, qhn);
        float s1 = 0.0f; uint32_t bd = 0u;
        const bool ok = pass1_score_and_bounds_int8_host(q8_row, m, q_big.data(), qhn, qok, s1, bd);
        check(!ok && bd == kBoundsFailClosed, "INT8 exact-FP32 intermediate overflow fails closed");

        auto pooled_ov = base_pooled;
        std::memcpy(pooled_ov.data() + 777 * kIdxDim, k_big.data(), kIdxDim * sizeof(float));
        const auto sh_ov = quantize_all(pooled_ov, n_bid + 1, kE12ModeInt8);
        const auto oracle_ov = run_stock_oracle_cpu(pooled_ov, dead, q_big, n_kv, n_bid, width);
        const auto got_ov = run_e12_v4_pipeline_cpu(pooled_ov, dead, sh_ov, q_big, n_kv, n_bid, width, 0, true);
        check(got_ov.stats.full_rescore == 1 && got_ov.ids == oracle_ov, "INT8 overflow block end-to-end 0-ULP");
    }
}

void test_negative_controls() {
    std::printf("5. negative controls (prove harness catches collapsed bounds, stale shadow, and forced fail flag)\n");
    std::mt19937 rng(777888u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    const int64_t width = 2048;
    const int64_t n_bid = 4096;
    const int64_t n_kv = n_bid * kIdxBlock;
    std::vector<float> pooled((size_t) (n_bid + 1) * kIdxDim);
    std::vector<float> dead(kIdxDim);
    std::vector<float> q_idx(kIdxHeads * kIdxDim);
    for (float& x : pooled) x = norm(rng);
    // Inject 10x outlier channels so INT8 quantization error exceeds histogram bin width if bounds are collapsed
    for (int64_t b = 0; b <= n_bid; ++b) {
        pooled[(size_t) b * kIdxDim + 0] *= 10.0f;
        pooled[(size_t) b * kIdxDim + 1] *= 10.0f;
    }
    for (float& x : dead) x = norm(rng);
    for (float& x : q_idx) x = norm(rng);

    const auto oracle = run_stock_oracle_cpu(pooled, dead, q_idx, n_kv, n_bid, width);

    for (int mode : {kE12ModeInt8, kE12ModeFp16}) {
        const auto sh = quantize_all(pooled, n_bid + 1, mode);

        // 5A: Forced zero-width bounds [s1, s1] MUST violate enclosure (and diverge on INT8)
        const auto broken = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true, true);
        check(broken.stats.enclosure_violations > 0, "neg-ctrl: collapsed bounds produce enclosure violations");
        if (mode == kE12ModeInt8) {
            check(broken.ids != oracle, "neg-ctrl: collapsed INT8 bounds cause top-k ID divergence");
        }

        // 5B: Stale/zeroed shadow row on a top block MUST trigger enclosure violation
        auto stale = sh;
        const int32_t hot_blk = oracle[0] / kIdxBlock;
        if (mode == kE12ModeFp16) {
            std::memset(stale.f16.data() + (size_t) hot_blk * kIdxDim, 0, kIdxDim * sizeof(uint16_t));
        } else {
            std::memset(stale.q8.data() + (size_t) hot_blk * kIdxDim, 0, kIdxDim);
        }
        stale.meta[(size_t) hot_blk] = 0u;
        const auto broken_sync = run_e12_v4_pipeline_cpu(pooled, dead, stale, q_idx, n_kv, n_bid, width, 0, true);
        check(broken_sync.stats.enclosure_violations > 0, "neg-ctrl: stale shadow row detected as enclosure violation");

        // 5C: Forced qhist.fail=1 triggers full_rescore and still returns exact 0-ULP
        const auto forced_fail = run_e12_v4_pipeline_cpu(pooled, dead, sh, q_idx, n_kv, n_bid, width, 0, true, false, true);
        check(forced_fail.stats.full_rescore == 1 && forced_fail.ids == oracle,
              "neg-ctrl: forced qhist.fail=1 cleanly recovers exact 0-ULP");
    }
}

}  // namespace

int main() {
    test_env_parsers_vram_and_layout();
    test_ieee754_and_histogram_primitives();
    test_boundaries_realistic_and_outliers();
    test_adversarial_edge_cases();
    test_negative_controls();
    if (g_fail != 0) {
        std::fprintf(stderr, "e12_decode_test: FAILED (%d failures / %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("e12_decode_test: ALL PASS (%d/%d checks)\n", g_checks, g_checks);
    return 0;
}
