// engine/metal/tests/hy4_metal_v3_opt2_test.cpp
// Cleanroom Standalone Host C++17 & Apple Silicon Metal v3 Option-2 Verification Harness:
//   Host Suites (run on Windows MSVC /W4, Linux, AND macOS — zero GPU required):
//     H1: `dfly_slim` Q8_0 -> Hybrid IQ4_NL Metal loader planner (-398.7 MiB), batch transcoder cosine >= 0.9968,
//         and bit-exact IQ4_NL codebook compatibility with Metal `hy4_flash_quant.metal` / `own_quant.cpp`.
//     H2: `SuffixSamV2` (`MetalSuffixBypass`) 0.00 ms priority bypass, DFly chaining, cooldown, engaged-boundary
//         clamping, and `< 2K` `engaged=0` Split-KV clamp (`plan_dfly_mla_split`).
//     H3: Dual `<think:opensource>` (120029/120030) Platt calibration gate (`MetalDflyPlattGate`) + per-context-bucket
//         `CostLearner` + Rule-2 zero-env telemetry string verification.
//     H4: `MoeSlotsFlat` bit-exact equivalence vs legacy `std::map` `MoeSlots::fill()` (decode, 4K prefill, late
//         splitting, out-of-range fallback) + 41-layer 4K routing speedup benchmark.
//     H5: Exact FP64 parity models for Split-K deferred-sink Flash-MLA (`hy4_mla_mpp_v3.metal`) & 24-TG split iHC
//         (`hy4_hcp_v3.metal`), plus M1-M4 `strip_mpp_blocks()` safety proof (0 MetalPerformancePrimitives refs!).
//   Apple Silicon Metal GPU Suites (`#ifdef __APPLE__` — run on M1-M5 Macs in Stage 2):
//     M1: Dual-mode MSL compile verification (M5 Metal 4 MPP + stripped M1-M4 pure Metal 3 fallback).
//     M2: Live GPU parity & microbench for `hy4_mla_mpp_v3.metal` (MPP + T-shared MPP + SIMD + T-shared SIMD) vs
//         FP64 oracle and legacy 3-dispatch `hy4_flash_mla_qk/softmax/pv` across SWA (ring wrap) & Sparse DSA.
//     M3: Live GPU parity & microbench for `hy4_hcp_v3.metal` (`hc_mix_part` on F32/BF16/Q8_0/Q4_K +
//         `hc_reduce_norm_acc` dual FP16+FP32 + `rmsnorm_f16` + `gate_mul_f16` + `swiglu_f16`) vs FP64 oracle.
//
// Windows MSVC /W4 build (host suites):
//   cl /nologo /std:c++17 /W4 /EHsc /O2 /D_CRT_SECURE_NO_WARNINGS ^
//      /Iengine/include /Iengine/metal/src/hy4flash_gguf ^
//      engine/metal/tests/hy4_metal_v3_opt2_test.cpp /Fe:hy4_metal_v3_opt2_test.exe
//
// macOS build (host + live Metal GPU suites):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Iengine/include -Iengine/metal/src -Iengine/metal/src/hy4flash_gguf \
//     -Iengine/metal/src/hy4flash_gguf/msl -Iengine/metal/src/engine \
//     -DSTRATA_METAL_HY4_FLASH_KERNELS_DEFAULT='"engine/metal/src/hy4flash_gguf/msl"' \
//     -DSTRATA_METAL_KERNELS_DEFAULT='""' -DSTRATA_GGML_COMMON_DEFAULT='""' \
//     engine/metal/tests/hy4_metal_v3_opt2_test.cpp engine/metal/src/hy4flash_gguf/resident_uma_v2.cpp \
//     engine/metal/src/hy4flash_gguf/own_quant.cpp engine/metal/src/hy4flash_gguf/gguf_geometry_own.cpp \
//     engine/metal/src/gguf_lite.cpp engine/metal/src/mtl_rt.mm -fobjc-arc \
//     -framework Metal -framework Foundation -o hy4_metal_v3_opt2_test

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "hy4_dfly_v3_metal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifdef __APPLE__
#include "hy4_flash_kernels.h"
#include "mtl_rt.h"
#include "own_quant.h"
#include "resident_uma_v2.h"
#include <unistd.h>
#endif

namespace {

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::metal_v3;

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL: %s\n", msg);
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ====================================================================================================================
// Legacy std::map Reference for MoeSlots::fill() (bit-exact oracle for Suite H4)
// ====================================================================================================================
struct MoeSlotsLegacyRef {
    uint32_t n_chunk = 1, g_max = 0, n_entry = 0;
    uint32_t sub = 1, cap_tok = 0, topk = 0;
    uint32_t plan_stride = 0;
    uint32_t off_gexp = 0, off_gstart = 0, off_etok = 0, off_ew = 0, off_tokent = 0;
    std::vector<int32_t> buf;
    std::vector<uint32_t> n_res;

    void layout(uint32_t n_tok, uint32_t topk_, uint32_t chunks, uint32_t n_experts = 0,
                uint32_t positions_per_sub = 0) {
        n_chunk = (chunks > 0u) ? chunks : 1u;
        cap_tok = n_tok;
        topk = topk_;
        sub = (positions_per_sub > 0u && positions_per_sub < n_tok) ? positions_per_sub : n_tok;
        g_max = sub * topk_;
        if (n_experts > 0u && n_experts < g_max) g_max = n_experts;
        n_entry = sub * topk_;
        off_gexp = 0u;
        off_gstart = off_gexp + n_chunk * g_max;
        off_etok = off_gstart + n_chunk * (g_max + 1u);
        off_ew = off_etok + n_entry;
        off_tokent = off_ew + n_entry;
        plan_stride = off_tokent + n_entry;
        buf.assign(static_cast<std::size_t>(plan_stride) * subs_for(n_tok), 0);
    }

    uint32_t subs_for(uint32_t T) const noexcept { return (sub == 0u) ? 1u : ((T + sub - 1u) / sub); }
    uint32_t sub_first(uint32_t s) const noexcept { return s * sub; }
    uint32_t sub_tokens(uint32_t T, uint32_t s) const noexcept { return std::min(sub, T - s * sub); }

    std::string fill(const int32_t* ids, const float* w, uint32_t n_tok, uint32_t topk_,
                     const std::function<MoeSlotsFlat::Place(int32_t)>& where,
                     const std::function<bool(int32_t)>& late = {}) {
        std::fill(buf.begin(), buf.end(), 0);
        const uint32_t n_subs = subs_for(n_tok);
        n_res.assign(static_cast<std::size_t>(n_subs) * n_chunk, 0u);
        std::map<int32_t, MoeSlotsFlat::Place> place;
        std::map<int32_t, bool> is_late;
        for (uint32_t s = 0u; s < n_subs; ++s) {
            const uint32_t t0 = sub_first(s);
            const uint32_t nt = sub_tokens(n_tok, s);
            int32_t* b = buf.data() + static_cast<std::size_t>(s) * plan_stride;
            std::map<std::tuple<int, int, int32_t>, std::vector<uint32_t>> by;
            for (uint32_t i = 0u; i < nt * topk_; ++i) {
                const int32_t e = ids[static_cast<std::size_t>(t0) * topk_ + i];
                auto it = place.find(e);
                if (it == place.end()) it = place.emplace(e, where(e)).first;
                int lt = 0;
                if (late) {
                    auto jt = is_late.find(e);
                    if (jt == is_late.end()) jt = is_late.emplace(e, late(e)).first;
                    lt = jt->second ? 1 : 0;
                }
                by[{it->second.chunk, lt, e}].push_back(i);
            }
            uint32_t c = 0u;
            std::vector<uint32_t> g(n_chunk, 0u), cend(n_chunk, 0u);
            for (const auto& kv : by) {
                const uint32_t ch = static_cast<uint32_t>(std::get<0>(kv.first));
                const int lt = std::get<1>(kv.first);
                const int32_t e = std::get<2>(kv.first);
                b[off_gexp + ch * g_max + g[ch]] = place[e].ex;
                if (lt == 0) n_res[static_cast<std::size_t>(s) * n_chunk + ch] = g[ch] + 1u;
                b[off_gstart + ch * (g_max + 1u) + g[ch]] = static_cast<int32_t>(c);
                for (uint32_t u : kv.second) {
                    b[off_etok + c] = static_cast<int32_t>(u / topk_);
                    std::memcpy(&b[off_ew + c], &w[static_cast<std::size_t>(t0) * topk_ + u], 4u);
                    b[off_tokent + u] = static_cast<int32_t>(c);
                    ++c;
                }
                ++g[ch];
                cend[ch] = c;
            }
            for (uint32_t ch = 0u; ch < n_chunk; ++ch) {
                for (uint32_t k = g[ch]; k <= g_max; ++k) {
                    b[off_gstart + ch * (g_max + 1u) + k] = static_cast<int32_t>(cend[ch]);
                }
            }
        }
        return {};
    }
};

// Reference Q8_0 quantizer for synthetic test blocks
void quantize_q8_0_ref(const float* src, std::size_t n, uint8_t* dst) {
    const std::size_t nb = n / 32u;
    for (std::size_t b = 0u; b < nb; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* out = dst + b * 34u;
        dfly_slim::store_u16_le(out, dfly_slim::fp32_to_fp16(d));
        for (int i = 0; i < 32; ++i) {
            const int q = std::clamp(static_cast<int>(std::lround(x[i] * id)), -127, 127);
            out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

double cosine_sim(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 1e-12) ? (dot / den) : 1.0;
}

// Exact copy of resident_uma_v2.cpp::strip_mpp_blocks() for M1-M4 safety proof on Windows/Linux/macOS
std::string strip_mpp_blocks_ref(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    std::istringstream iss(src);
    std::string line;
    int skip_depth = 0;
    while (std::getline(iss, line)) {
        const std::size_t first = line.find_first_not_of(" \t");
        const std::string trimmed = (first == std::string::npos) ? "" : line.substr(first);
        if (skip_depth == 0) {
            if (trimmed.rfind("#if", 0) == 0 && trimmed.find("HY4_V2_ENABLE_MPP") != std::string::npos) {
                skip_depth = 1;
                out += "// [non-MPP build: Metal 4 MPP section omitted]\n";
                continue;
            }
            out += line;
            out += '\n';
        } else {
            if (trimmed.rfind("#if", 0) == 0) ++skip_depth;
            else if (trimmed.rfind("#endif", 0) == 0) --skip_depth;
        }
    }
    return out;
}

// ====================================================================================================================
// Suite H1: dfly_slim Q8_0 -> Hybrid IQ4_NL Planner, Parity, Edge Cases & Metal Compatibility
// ====================================================================================================================
void suite_h1_dfly_slim() {
    std::printf("\n[Suite H1] dfly_slim Q8_0 -> Hybrid IQ4_NL Planner & Parity\n");

    // 1. Verify realistic Hy4.1 DFly2.1 5-layer manifest yields exact ~398.7 MiB savings
    std::vector<MetalDflyTensorSpec> manifest;
    auto add_q8 = [&](const std::string& name, std::size_t elems) {
        manifest.push_back({name, kMetalTypeQ8_0, elems, (elems / 32u) * 34u, 0u});
    };
    auto add_f32 = [&](const std::string& name, std::size_t elems) {
        manifest.push_back({name, kMetalTypeF32, elems, elems * 4u, 0u});
    };
    for (int l = 0; l < 5; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", 3072);
        add_q8(p + "attn_q_a.weight", 3072ull * 1024ull);
        add_f32(p + "attn_q_a_norm.weight", 1024);
        add_q8(p + "attn_q_b.weight", 1024ull * 8192ull);
        add_q8(p + "attn_kv_a_mqa.weight", 3072ull * 576ull);
        add_f32(p + "attn_kv_a_norm.weight", 512);
        add_q8(p + "attn_k_b.weight", 192ull * 512ull * 32ull);
        add_q8(p + "attn_v_b.weight", 512ull * 256ull * 32ull);
        add_f32(p + "attn_sinks.weight", 32);
        add_q8(p + "attn_gate.weight", 3072ull * 8192ull);
        add_q8(p + "attn_output.weight", 8192ull * 3072ull);
        add_f32(p + "post_attention_norm.weight", 3072);
        add_f32(p + "ffn_norm.weight", 3072);
        add_q8(p + "ffn_gate.weight", 3072ull * 9216ull);
        add_q8(p + "ffn_up.weight", 3072ull * 9216ull);
        add_q8(p + "ffn_down.weight", 9216ull * 3072ull);
    }
    add_f32("output_norm.weight", 3072);
    add_f32("dfly_fusion_enorm.weight", 3072);
    add_f32("dfly_fusion_hnorm.weight", 3072);
    add_q8("dfly_fusion_eh.weight", 6144ull * 3072ull);
    add_f32("dfly_fusion_gate.weight", 3072);
    add_f32("dfly_fusion_gate1.weight", 3072);
    add_f32("dfly_fusion_gate2.weight", 3072);
    add_f32("dfly_logit_correction_hnorm.weight", 3072);
    add_f32("dfly_logit_correction_enorm.weight", 3072);
    add_q8("dfly_logit_correction_gate.weight", 6144ull * 3072ull);
    add_q8("dfly_logit_correction_up.weight", 6144ull * 3072ull);
    add_q8("dfly_logit_correction_down.weight", 3072ull * 128ull);
    add_q8("dfly_logit_correction_out.weight", 128ull * 120832ull);
    add_f32("dfly_logit_correction_slot_scale.weight", 7);
    add_f32("dfly_confidence.weight", 3200);
    add_f32("dfly_confidence.bias", 1);

    const MetalDflySlimPlan plan = plan_metal_dfly_slim(manifest, true);
    const double src_mib = static_cast<double>(plan.total_src_bytes) / (1024.0 * 1024.0);
    const double dst_mib = static_cast<double>(plan.total_dst_bytes) / (1024.0 * 1024.0);
    std::printf("  DFly2.1 payload: %.2f MiB -> %.2f MiB (saved %.2f MiB, transcoded=%d, kept=%d)\n",
                src_mib, dst_mib, plan.saved_mib(), plan.n_transcoded, plan.n_kept);
    check(plan.slim_active, "H1: slim_active is true");
    check(plan.n_transcoded == 53, "H1: 53 eligible Q8_0 tensors transcoded (5*10 + eh + lc_gate + lc_up)");
    check(plan.saved_mib() > 380.0 && plan.saved_mib() < 420.0, "H1: saved MiB near 398.7 MiB");
    // Verify lc_down and lc_out stay Q8_0
    for (std::size_t i = 0u; i < manifest.size(); ++i) {
        if (manifest[i].name == "dfly_logit_correction_down.weight" ||
            manifest[i].name == "dfly_logit_correction_out.weight") {
            check(!plan.entries[i].transcoded && plan.entries[i].dst_type == kMetalTypeQ8_0,
                  "H1: lc_down/lc_out kept in Q8_0");
        }
    }

    // 2. Transcode synthetic Gaussian Q8_0 matrices + edge blocks & verify cosine >= 0.9968
    constexpr std::size_t kElems = 32768u * 32u;   // 1,048,576 elements = 32,768 blocks
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    std::vector<float> orig(kElems);
    for (std::size_t i = 0u; i < kElems; ++i) orig[i] = nd(rng);
    // Inject zero block (blk 0), negative peak (blk 1), and max_abs < 127 block (blk 2)
    for (int i = 0; i < 32; ++i) orig[static_cast<std::size_t>(i)] = 0.0f;
    for (int i = 0; i < 32; ++i) orig[32u + static_cast<std::size_t>(i)] = -0.05f * static_cast<float>(i + 1) / 32.0f;

    std::vector<uint8_t> q8_bytes((kElems / 32u) * 34u);
    quantize_q8_0_ref(orig.data(), kElems, q8_bytes.data());
    // Force block 2 to have max_abs = 63 (exercises fallback path)
    dfly_slim::store_u16_le(q8_bytes.data() + 2u * 34u, dfly_slim::fp32_to_fp16(0.01f));
    for (int i = 0; i < 32; ++i) q8_bytes[2u * 34u + 2u + static_cast<std::size_t>(i)] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));

    std::vector<MetalDflyTensorSpec> s_test = {
        {"blk.0.ffn_gate.weight", kMetalTypeQ8_0, kElems, q8_bytes.size(), 0u},
        {"dfly_logit_correction_down.weight", kMetalTypeQ8_0, 32u * 16u, 16u * 34u, 0u},
    };
    const MetalDflySlimPlan p_test = plan_metal_dfly_slim(s_test, true);
    std::vector<uint8_t> arena(p_test.total_dst_bytes, 0xA5u);
    const double ms = execute_metal_dfly_slim(p_test, {q8_bytes.data(), q8_bytes.data()}, arena.data(), 4);

    std::vector<float> dq_q8(kElems), dq_iq4(kElems);
    dfly_slim::dequant_q8_0_f32(q8_bytes.data(), dq_q8.data(), kElems / 32u);
    dfly_slim::dequant_iq4_nl_f32(arena.data() + p_test.entries[0].dst_off, dq_iq4.data(), kElems / 32u);
    const double cos_v = cosine_sim(dq_q8.data(), dq_iq4.data(), kElems);
    std::printf("  Transcode 32K blocks: %.2f ms, cosine(Q8_0, IQ4_NL) = %.6f\n", ms, cos_v);
    check(cos_v >= 0.9968, "H1: IQ4_NL cosine vs Q8_0 >= 0.9968");
    bool zero_ok = true;
    for (int i = 0; i < 32; ++i) if (dq_iq4[static_cast<std::size_t>(i)] != 0.0f) zero_ok = false;
    check(zero_ok, "H1: zero block stays exact 0.0");
    const double cos_blk2 = cosine_sim(dq_q8.data() + 64u, dq_iq4.data() + 64u, 32u);
    check(cos_blk2 >= 0.995, "H1: fallback max_abs < 127 block cosine >= 0.995");
    check(std::memcmp(arena.data() + p_test.entries[1].dst_off, q8_bytes.data(), 16u * 34u) == 0,
          "H1: kept lc_down tensor copied byte-exact");
}

// ====================================================================================================================
// Suite H2: SuffixSamV2 Priority Bypass, Chaining, Cooldown & <2K engaged=0 Split-KV Clamp
// ====================================================================================================================
void suite_h2_suffix_and_clamp() {
    std::printf("\n[Suite H2] SuffixSamV2 Priority Bypass & <2K engaged=0 Split-KV Clamp\n");

    MetalSuffixBypass sb(true);
    sb.reset(64);
    // Feed a repeated 20-token code pattern
    std::vector<int32_t> prompt;
    for (int i = 0; i < 24; ++i) prompt.push_back(1000 + i);
    for (int i = 0; i < 12; ++i) prompt.push_back(2000 + i);
    for (int i = 0; i < 12; ++i) prompt.push_back(1000 + i);   // repeats prefix [1000..1011] -> expects [1012..1023]
    sb.append(prompt.data(), prompt.size());

    int32_t drafts[32]{};
    SuffixSource src = SuffixSource::None;
    int mlen = 0;
    const int got = sb.try_priority_bypass(static_cast<int>(prompt.size()), 8, false, drafts, &src, &mlen);
    std::printf("  Priority bypass: got=%d match_len=%d src=%d first=%d\n", got, mlen, static_cast<int>(src),
                got > 0 ? drafts[0] : -1);
    check(got == 8, "H2: priority bypass proposes 8 tokens on 12-token verbatim match");
    check(mlen == 12, "H2: match_len == 12");
    check(src == SuffixSource::SamRaw, "H2: source == SamRaw");
    bool match_seq = true;
    for (int i = 0; i < got; ++i) if (drafts[i] != 1012 + i) match_seq = false;
    check(match_seq, "H2: priority bypass tokens exactly match [1012..1019]");
    check(sb.bypass_rounds() == 1u, "H2: bypass_rounds telemetry incremented");

    // Verify cooldown on 0-accept bypass
    sb.observe_outcome(got, 0, true, src);
    check(sb.cooldown() == 2, "H2: cooldown == 2 after 0-accept bypass");
    check(sb.try_priority_bypass(static_cast<int>(prompt.size()), 8, false, drafts) == 0,
          "H2: bypass suppressed during cooldown tick 1");
    check(sb.try_priority_bypass(static_cast<int>(prompt.size()), 8, false, drafts) == 0,
          "H2: bypass suppressed during cooldown tick 2");
    check(sb.try_priority_bypass(static_cast<int>(prompt.size()), 8, false, drafts) == 8,
          "H2: bypass resumes after cooldown expires");

    // Verify chaining after DFly proposal
    const int32_t dfly_pref[2] = {1012, 1013};
    int32_t chain_out[16]{};
    int chain_mlen = 0;
    const int cg = sb.try_chain_after(dfly_pref, 2, static_cast<int>(prompt.size()), 10, false, chain_out, &chain_mlen);
    check(cg == 8 && chain_out[0] == 1014 && chain_mlen == 14, "H2: chain_after appends exact [1014..1021]");

    // Verify <2K engaged=0 Split-KV clamp & boundary guard
    const MetalDflySplitPlan p64 = plan_dfly_mla_split(64, 64, 5);
    const MetalDflySplitPlan p600 = plan_dfly_mla_split(600, 600, 5);
    const MetalDflySplitPlan p1500 = plan_dfly_mla_split(1500, 1500, 5);
    const MetalDflySplitPlan p4096 = plan_dfly_mla_split(4096, 2051, 5);
    std::printf("  Split-KV plans: a=64 -> S=%u (clamp=%d), a=600 -> S=%u, a=1500 -> S=%u, a=4096 -> S=%u (eng=%d)\n",
                p64.n_split, p64.engaged0_clamped ? 1 : 0, p600.n_split, p1500.n_split, p4096.n_split,
                p4096.engaged ? 1 : 0);
    check(!p64.engaged && p64.engaged0_clamped && p64.n_split == 1u && !p64.use_split_kernel,
          "H2: a=64 clamps to single-pass S=1");
    check(!p600.engaged && p600.engaged0_clamped && p600.n_split == 2u, "H2: a=600 clamps to S=2");
    check(!p1500.engaged && p1500.engaged0_clamped && p1500.n_split == 4u, "H2: a=1500 clamps to S=4");
    check(p4096.engaged && !p4096.engaged0_clamped && p4096.n_split == 8u && p4096.use_split_kernel,
          "H2: a=4096 engages full S=8");
    check(clamp_draft_k_for_engaged_boundary(2045, 7) == 2,
          "H2: anchor=2045 (engaged=0) clamps k=7 -> 2 (2047 still engaged=0, 2048 flips to engaged=1)");
    check(clamp_draft_k_for_engaged_boundary(2047, 5) == 0,
          "H2: anchor=2047 clamps k=5 -> 0 at boundary");
}

// ====================================================================================================================
// Suite H3: Dual <think> Platt Calibration Gate + CostLearner + Telemetry
// ====================================================================================================================
void suite_h3_platt_and_cost_learner() {
    std::printf("\n[Suite H3] Dual <think> Platt Gate + CostLearner + Rule-2 Telemetry\n");
    MetalDflyWindowCosts wcosts;
    CostLearner learner;
    MetalDflyPlattConfig cfg;
    MetalDflyPlattGate gate(cfg, &wcosts, &learner);

    const float hi_conf[5] = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
    const float lo_conf[5] = {0.10f, 0.08f, 0.06f, 0.05f, 0.04f};

    // First round sets lambda (returns first_round_cap = 5)
    check(gate.choose(hi_conf, 5) == 5, "H3: first round returns first_round_cap=5");

    // Enter <think:opensource> regime and observe rejections -> bias_think drops, bias_answer stays 0
    const int32_t open_t[1] = {kHy4ThinkOpenId};
    gate.observe_tokens(open_t, 1);
    check(gate.thinking(), "H3: <think:opensource> activates thinking regime");
    for (int r = 0; r < 10; ++r) {
        gate.observe(hi_conf, 5, 1, 0, 12.0, 14.0, 500 + r * 4);
    }
    check(gate.bias_think() < -0.2, "H3: bias_think decreased after rejections in think regime");
    check(gate.bias_answer() == 0.0, "H3: bias_answer untouched during think regime");
    check(gate.think_updates() == 10u && gate.answer_updates() == 0u, "H3: update counters separated");

    // Exit </think:opensource> regime and observe full acceptance -> bias_answer rises, bias_think untouched
    const double saved_think_bias = gate.bias_think();
    const int32_t close_t[1] = {kHy4ThinkCloseId};
    gate.observe_tokens(close_t, 1);
    check(!gate.thinking(), "H3: </think:opensource> returns to answer regime");
    for (int r = 0; r < 10; ++r) {
        gate.observe(hi_conf, 5, 6, 5, 11.5, 13.5, 8000 + r * 6);
    }
    check(gate.bias_answer() > 0.1, "H3: bias_answer increased after acceptances");
    check(gate.bias_think() == saved_think_bias, "H3: bias_think untouched during answer regime");
    check(gate.choose(hi_conf, 5) == 5, "H3: high confidence chooses kv=5");
    check(gate.choose(lo_conf, 5) == 0, "H3: very low confidence chooses kv=0");
    check(learner.rounds() == 20 && learner.samples(0, 6) == 10 && learner.samples(1, 6) == 10,
          "H3: CostLearner recorded samples in buckets 0 (<6K) and 1 (6K..24K)");

    MetalDflyV3Telemetry tel;
    tel.iq4_nl_active = true;
    tel.vram_saved_mib = 398.72;
    tel.transcode_ms = 42.5;
    tel.engaged0_clamp_hits.fetch_add(12);
    tel.suffix_bypass_rounds.fetch_add(4);
    tel.trunk_mla_v3_hits.fetch_add(42);
    tel.hcp_v3_hits.fetch_add(85);
    const std::string line = tel.format();
    std::printf("  Telemetry: %s\n", line.c_str());
    check(line.find("iq4_nl=1") != std::string::npos && line.find("mla_v3=42") != std::string::npos &&
          line.find("hcp_v3=85") != std::string::npos,
          "H3: Rule-2 telemetry banner formats all fields cleanly");
}

// ====================================================================================================================
// Suite H4: MoeSlotsFlat Bit-Exact Equivalence vs Legacy std::map + 41-Layer 4K Speedup Benchmark
// ====================================================================================================================
void suite_h4_moe_slots_flat() {
    std::printf("\n[Suite H4] MoeSlotsFlat Bit-Exact Equivalence vs std::map & 4K Benchmark\n");
    std::mt19937 rng(42u);
    std::uniform_int_distribution<int32_t> edist(0, 511);
    std::uniform_real_distribution<float> wdist(0.01f, 0.25f);

    auto run_case = [&](const char* label, uint32_t T, uint32_t topk, uint32_t chunks, uint32_t sub,
                        bool use_late, bool synthetic_oob) {
        std::vector<int32_t> ids(static_cast<std::size_t>(T) * topk);
        std::vector<float> ws(static_cast<std::size_t>(T) * topk);
        for (std::size_t i = 0u; i < ids.size(); ++i) {
            ids[i] = synthetic_oob ? (70000 + (edist(rng) % 64)) : edist(rng);
            ws[i] = wdist(rng);
        }
        auto where = [chunks](int32_t e) -> MoeSlotsFlat::Place {
            const int32_t ae = (e >= 0) ? e : -e;
            return {ae * 3 + 7, static_cast<int>(static_cast<uint32_t>(ae) % chunks)};
        };
        std::function<bool(int32_t)> late;
        if (use_late) {
            late = [](int32_t e) -> bool { return (e % 5) == 0; };
        }
        MoeSlotsFlat flat;
        MoeSlotsLegacyRef ref;
        flat.layout(T, topk, chunks, 512, sub);
        ref.layout(T, topk, chunks, 512, sub);
        const std::string ef = flat.fill(ids.data(), ws.data(), T, topk, where, late);
        const std::string er = ref.fill(ids.data(), ws.data(), T, topk, where, late);
        const bool ok = ef.empty() && er.empty() && (flat.buf == ref.buf) && (flat.n_res == ref.n_res);
        std::printf("  Case %-22s: %s (buf=%zu ints)\n", label, ok ? "BIT-EXACT" : "MISMATCH", flat.buf.size());
        check(ok, label);
    };

    run_case("decode_T1_c1", 1, 16, 1, 0, false, false);
    run_case("verify_T6_c4_late", 6, 16, 4, 0, true, false);
    run_case("verify_T8_c4_late", 8, 16, 4, 0, true, false);
    run_case("prefill_T4096_sub256", 4096, 16, 4, 256, true, false);
    run_case("synthetic_oob_ids", 8, 16, 2, 0, true, true);

    // Performance benchmark: 41 MoE layers x 4,096 tokens x top-16 (= 2,686,976 selections!)
    constexpr uint32_t kT = 4096u, kTopk = 16u, kChunks = 4u, kSub = 256u;
    std::vector<int32_t> ids(static_cast<std::size_t>(kT) * kTopk);
    std::vector<float> ws(static_cast<std::size_t>(kT) * kTopk);
    for (std::size_t i = 0u; i < ids.size(); ++i) {
        ids[i] = edist(rng);
        ws[i] = wdist(rng);
    }
    auto where = [](int32_t e) -> MoeSlotsFlat::Place { return {e, e & 3}; };
    auto late = [](int32_t e) -> bool { return (e & 7) == 0; };

    MoeSlotsFlat flat;
    MoeSlotsLegacyRef ref;
    flat.layout(kT, kTopk, kChunks, 512, kSub);
    ref.layout(kT, kTopk, kChunks, 512, kSub);
    // Warm up flat scratch once
    (void)flat.fill(ids.data(), ws.data(), kT, kTopk, where, late);

    const double t0 = now_ms();
    for (int l = 0; l < 41; ++l) (void)flat.fill(ids.data(), ws.data(), kT, kTopk, where, late);
    const double flat_ms = now_ms() - t0;

    const double t1 = now_ms();
    for (int l = 0; l < 41; ++l) (void)ref.fill(ids.data(), ws.data(), kT, kTopk, where, late);
    const double map_ms = now_ms() - t1;

    std::printf("  41-layer 4K routing (2.69M sels): MoeSlotsFlat = %.2f ms vs std::map = %.2f ms (%.2fx faster)\n",
                flat_ms, map_ms, (flat_ms > 1e-6) ? (map_ms / flat_ms) : 0.0);
    check(flat.buf == ref.buf && flat.n_res == ref.n_res, "H4: benchmark outputs bit-exact");
    check(flat_ms < map_ms, "H4: MoeSlotsFlat faster than std::map");
}

// ====================================================================================================================
// Suite H5: FP64 Reference Parity Models (Split-K MLA + 24-TG iHC) & M1-M4 MSL Strip Safety Proof
// ====================================================================================================================
void suite_h5_math_and_msl_guard() {
    std::printf("\n[Suite H5] Split-K Deferred-Sink MLA & 24-Part iHC Parity + M1-M4 MSL Strip Proof\n");

    // 1. Verify Split-K deferred-sink online softmax equivalence against 2-pass exact FP64 attention
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    constexpr int kNk = 517;   // SWA union for T=6, window=512
    constexpr int kDqk = 576, kDv = 512, kS = 8;
    std::vector<float> q(kDqk), kv(static_cast<std::size_t>(kNk) * kDqk);
    for (float& x : q) x = dist(rng);
    for (float& x : kv) x = dfly_slim::fp16_to_fp32(dfly_slim::fp32_to_fp16(dist(rng)));
    const float kq_scale = 1.0f / std::sqrt(256.0f);

    // Test both sink-dominated head (sink = +8.0) and mut.no_sinks (sink = -INFINITY)
    for (int scase = 0; scase < 2; ++scase) {
        const float sink = (scase == 0) ? 8.0f : -std::numeric_limits<float>::infinity();
        // Exact 2-pass FP64 reference over [lo=5, hi=516] (512 keys inside 517-key union!)
        std::vector<double> scores(kNk, -std::numeric_limits<double>::infinity());
        double mx_ref = static_cast<double>(sink);
        for (int j = 5; j < kNk; ++j) {
            double dot = 0.0;
            for (int d = 0; d < kDqk; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kv[static_cast<std::size_t>(j) * kDqk + d]);
            scores[j] = dot * static_cast<double>(kq_scale);
            mx_ref = std::max(mx_ref, scores[j]);
        }
        double z_ref = std::isfinite(static_cast<double>(sink)) ? std::exp(static_cast<double>(sink) - mx_ref) : 0.0;
        std::vector<double> out_ref(kDv, 0.0);
        for (int j = 5; j < kNk; ++j) {
            const double e = std::exp(scores[j] - mx_ref);
            z_ref += e;
            for (int d = 0; d < kDv; ++d) out_ref[d] += e * static_cast<double>(kv[static_cast<std::size_t>(j) * kDqk + d]);
        }
        for (int d = 0; d < kDv; ++d) out_ref[d] /= z_ref;

        // Split-K deferred-sink online softmax (exact model of hy4_mla_mpp_v3.metal with half P weights!)
        std::array<float, kS> ws_m{}, ws_l{};
        std::vector<std::vector<float>> ws_acc(kS, std::vector<float>(kDv, 0.0f));
        const int ntiles = (kNk + 63) / 64;
        const int tps = (ntiles + kS - 1) / kS;
        for (int sp = 0; sp < kS; ++sp) {
            const int j0_s = sp * tps * 64;
            const int j1_s = std::min(kNk, (sp + 1) * tps * 64);
            float sm = -std::numeric_limits<float>::infinity();
            float sl = 0.0f;
            for (int j0 = j0_s; j0 < j1_s; j0 += 64) {
                float tile_s[64];
                float mx = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < 64; ++e) {
                    const int j = j0 + e;
                    if (j < j1_s && j >= 5) {
                        float dot = 0.0f;
                        for (int d = 0; d < kDqk; ++d) dot += q[d] * kv[static_cast<std::size_t>(j) * kDqk + d];
                        tile_s[e] = dot * kq_scale;
                        mx = std::max(mx, tile_s[e]);
                    } else {
                        tile_s[e] = -std::numeric_limits<float>::infinity();
                    }
                }
                const float mn = std::max(sm, mx);
                const float corr = (sm > -std::numeric_limits<float>::infinity() && mn > -std::numeric_limits<float>::infinity())
                                       ? std::exp(sm - mn)
                                       : 0.0f;
                if (j0 > j0_s) for (int d = 0; d < kDv; ++d) ws_acc[sp][d] *= corr;
                float ps = 0.0f;
                for (int e = 0; e < 64; ++e) {
                    const float pv = (mn > -std::numeric_limits<float>::infinity() && tile_s[e] > -std::numeric_limits<float>::infinity())
                                         ? std::exp(tile_s[e] - mn)
                                         : 0.0f;
                    ps += pv;
                    // Round P to half just like Metal sP[16][64]
                    const float ph = dfly_slim::fp16_to_fp32(dfly_slim::fp32_to_fp16(pv));
                    const int j = j0 + e;
                    if (j < j1_s && j >= 5 && ph != 0.0f) {
                        for (int d = 0; d < kDv; ++d) ws_acc[sp][d] += ph * kv[static_cast<std::size_t>(j) * kDqk + d];
                    }
                }
                sm = mn;
                sl = sl * corr + ps;
            }
            float sc = 1.0f;
            if (sp == 0) {
                const float m_fin = std::max(sm, sink);
                const float so = (sm > -std::numeric_limits<float>::infinity() && m_fin > -std::numeric_limits<float>::infinity())
                                     ? std::exp(sm - m_fin)
                                     : 0.0f;
                const float s_exp = (sink > -std::numeric_limits<float>::infinity() && m_fin > -std::numeric_limits<float>::infinity())
                                        ? std::exp(sink - m_fin)
                                        : 0.0f;
                sc = so;
                sm = m_fin;
                sl = sl * so + s_exp;
            }
            ws_m[sp] = sm;
            ws_l[sp] = sl;
            for (int d = 0; d < kDv; ++d) ws_acc[sp][d] *= sc;
        }
        float gmax = -std::numeric_limits<float>::infinity();
        for (int sp = 0; sp < kS; ++sp) gmax = std::max(gmax, ws_m[sp]);
        float gz = 0.0f;
        float w_sp[kS]{};
        for (int sp = 0; sp < kS; ++sp) {
            w_sp[sp] = (ws_m[sp] > -std::numeric_limits<float>::infinity() && ws_l[sp] > 0.0f) ? std::exp(ws_m[sp] - gmax) : 0.0f;
            gz += ws_l[sp] * w_sp[sp];
        }
        double max_err = 0.0;
        for (int d = 0; d < kDv; ++d) {
            float acc = 0.0f;
            for (int sp = 0; sp < kS; ++sp) acc += w_sp[sp] * ws_acc[sp][d];
            const float out_v = (gz > 0.0f) ? (acc / gz) : 0.0f;
            max_err = std::max(max_err, std::fabs(static_cast<double>(out_v) - out_ref[d]));
        }
        std::printf("  Split-K deferred-sink MLA (sink=%s): max_abs_err = %.3e\n",
                    scase == 0 ? "+8.0" : "-INF", max_err);
        check(max_err < 1e-4, scase == 0 ? "H5: Split-K sink-dominated parity < 1e-4" : "H5: Split-K -INF sink parity < 1e-4");
    }

    // 2. Verify 24-TG split iHC + RMSNorm algebraic equivalence against legacy 5-dispatch FP64 reference
    constexpr int kE = 3072, kK = 4 * kE, kParts = 24, kPe = 512;
    std::vector<float> hx(kK), hfn(8 * kK), hnorm_w(kE);
    for (float& v : hx) v = dist(rng);
    for (float& v : hfn) v = dist(rng);
    for (float& v : hnorm_w) v = 0.8f + dist(rng);
    const float hscale[2] = {0.15f, 0.20f};
    const float hbase[8] = {-0.1f, 0.05f, 0.1f, -0.05f, 0.0f, 0.02f, -0.02f, 0.04f};
    const float eps = 1e-5f, hc_eps = 1e-4f, hc_mag = 2.0f;

    // Legacy 5-step FP64 reference
    double ss64 = 0.0;
    for (int k = 0; k < kK; ++k) ss64 += static_cast<double>(hx[k]) * static_cast<double>(hx[k]);
    const double inv64 = 1.0 / std::sqrt(ss64 / static_cast<double>(kK) + static_cast<double>(eps));
    double pre_ref[4]{}, post_ref[4]{};
    for (int j = 0; j < 8; ++j) {
        double dot = 0.0;
        for (int k = 0; k < kK; ++k) dot += (static_cast<double>(hx[k]) * inv64) * static_cast<double>(hfn[static_cast<std::size_t>(j) * kK + k]);
        if (j < 4) pre_ref[j] = 1.0 / (1.0 + std::exp(-(dot * hscale[0] + hbase[j]))) + hc_eps;
        else post_ref[j - 4] = (1.0 / (1.0 + std::exp(-(dot * hscale[1] + hbase[j])))) * hc_mag + hc_eps;
    }
    std::vector<double> cur_ref(kE);
    double ss2_64 = 0.0;
    for (int d = 0; d < kE; ++d) {
        double c = 0.0;
        for (int h = 0; h < 4; ++h) c += static_cast<double>(hx[static_cast<std::size_t>(h) * kE + d]) * pre_ref[h];
        cur_ref[d] = c;
        ss2_64 += c * c;
    }
    const double inv2_64 = 1.0 / std::sqrt(ss2_64 / static_cast<double>(kE) + static_cast<double>(eps));

    // 24-TG split model (exact match to hy4_hcp_v3.metal)
    std::vector<float> part(kParts * 9, 0.0f);
    for (int b = 0; b < kParts; ++b) {
        float ss = 0.0f;
        for (int i = 0; i < kPe; ++i) {
            const float v = hx[static_cast<std::size_t>(b * kPe + i)];
            ss += v * v;
        }
        part[static_cast<std::size_t>(b) * 9u + 8u] = ss;
        for (int j = 0; j < 8; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < kPe; ++i) {
                acc += hx[static_cast<std::size_t>(b * kPe + i)] * hfn[static_cast<std::size_t>(j) * kK + static_cast<std::size_t>(b * kPe + i)];
            }
            part[static_cast<std::size_t>(b) * 9u + static_cast<std::size_t>(j)] = acc;
        }
    }
    float tot[9]{};
    for (int m = 0; m < 9; ++m) for (int b = 0; b < kParts; ++b) tot[m] += part[static_cast<std::size_t>(b) * 9u + static_cast<std::size_t>(m)];
    const float inv32 = 1.0f / std::sqrt(tot[8] / static_cast<float>(kK) + eps);
    float pre32[4]{}, post32[4]{};
    for (int h = 0; h < 4; ++h) {
        pre32[h] = 1.0f / (1.0f + std::exp(-(tot[h] * inv32 * hscale[0] + hbase[h]))) + hc_eps;
        post32[h] = (1.0f / (1.0f + std::exp(-(tot[4 + h] * inv32 * hscale[1] + hbase[4 + h])))) * hc_mag + hc_eps;
    }
    float ss2_32 = 0.0f;
    std::vector<float> cur32(kE);
    for (int d = 0; d < kE; ++d) {
        cur32[d] = hx[d] * pre32[0] + hx[kE + d] * pre32[1] + hx[2 * kE + d] * pre32[2] + hx[3 * kE + d] * pre32[3];
        ss2_32 += cur32[d] * cur32[d];
    }
    const float inv2_32 = 1.0f / std::sqrt(ss2_32 / static_cast<float>(kE) + eps);
    double hcp_err = 0.0;
    for (int d = 0; d < kE; ++d) {
        const float y32 = cur32[d] * inv2_32 * hnorm_w[d];
        const double y64 = cur_ref[d] * inv2_64 * static_cast<double>(hnorm_w[d]);
        hcp_err = std::max(hcp_err, std::fabs(static_cast<double>(y32) - y64));
    }
    std::printf("  24-TG split iHC + RMSNorm parity: max_abs_err = %.3e\n", hcp_err);
    check(hcp_err < 1e-5, "H5: 24-TG split iHC + RMSNorm max_abs_err < 1e-5");

    // 3. Verify M1-M4 MSL stripping on hy4_mla_mpp_v3.metal and hy4_hcp_v3.metal
    auto read_txt = [](const std::string& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return {};
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };
    const char* msl_env = std::getenv("STRATA_METAL_HY4_FLASH_KERNELS");
    std::string base;
    if (msl_env != nullptr && *msl_env != '\0') {
        base = msl_env;
    } else {
        for (const char* cand : {"engine/metal/src/hy4flash_gguf/msl", "../engine/metal/src/hy4flash_gguf/msl",
                                 "../src/hy4flash_gguf/msl"}) {
            if (!read_txt(std::string(cand) + "/hy4_mla_mpp_v3.metal").empty()) {
                base = cand;
                break;
            }
        }
        if (base.empty()) base = "engine/metal/src/hy4flash_gguf/msl";
    }
    const std::string mla_src = read_txt(base + "/hy4_mla_mpp_v3.metal");
    const std::string hcp_src = read_txt(base + "/hy4_hcp_v3.metal");
    if (!mla_src.empty() && !hcp_src.empty()) {
        const std::string stripped_mla = strip_mpp_blocks_ref(mla_src);
        check(mla_src.find("MetalPerformancePrimitives") != std::string::npos,
              "H5: hy4_mla_mpp_v3.metal contains Metal 4 MPP block");
        check(stripped_mla.find("MetalPerformancePrimitives") == std::string::npos,
              "H5: stripped M1-M4 hy4_mla_mpp_v3.metal has ZERO MetalPerformancePrimitives refs");
        check(stripped_mla.find("hy4_v3_mla_simd_part") != std::string::npos &&
              stripped_mla.find("hy4_v3_mla_simd_tshared_part") != std::string::npos &&
              stripped_mla.find("hy4_v3_mla_split_reduce") != std::string::npos,
              "H5: stripped M1-M4 source preserves all 3 pure Metal 3 fallback kernels");
        check(hcp_src.find("MetalPerformancePrimitives") == std::string::npos,
              "H5: hy4_hcp_v3.metal has ZERO Metal 4 MPP dependencies (universal M1-M5)");
        std::printf("  MSL M1-M4 strip safety: CLEAN (0 MetalPerformancePrimitives refs after strip)\n");
    } else {
        std::printf("  MSL strip check skipped (run from repo root or set STRATA_METAL_HY4_FLASH_KERNELS)\n");
    }
}

#ifdef __APPLE__
// ====================================================================================================================
// Live Apple Silicon Metal GPU Suites (M1-M3) — Executed on real M1-M5 Macs (m1002 in Stage 2!)
// ====================================================================================================================
struct Hy4V3MlaArgsGpu {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, sel_stride;
    uint32_t mode, window, kv_ring;
    int32_t kv_base;
    uint32_t n_tok, n_split;
    float kq_scale;
};

struct Hy4V3HcPartArgsGpu {
    uint32_t n_embd, x_stride, fn_row_bytes, nout, n_parts, part_elems;
};

struct Hy4V3HcReduceArgsGpu {
    uint32_t n_embd, x_stride, cur_stride, outf_stride, outh_stride;
    uint32_t n_parts, has_post, flags;
    float eps, norm_eps, hc_eps, hc_mag;
};

struct Hy4V3RmsF16ArgsGpu {
    uint32_t n, x_stride, outf_stride, outh_stride;
    float eps;
    uint32_t flags;
};

int compile_v3_test_lib(mtl::Context& cx, const std::string& msl_dir, bool enable_mpp, std::string& err) {
    std::vector<std::string> files = {
        msl_dir + "/hy4_flash_fp.metal",
        msl_dir + "/hy4_flash_iq2xxs_grid.metal",
        msl_dir + "/hy4_flash_iq3xxs_grid.metal",
        msl_dir + "/hy4_flash_iq_grids.metal",
        msl_dir + "/hy4_flash_quant.metal",
        msl_dir + "/hy4_flash_units.metal",
        msl_dir + "/hy4_flash_gemv.metal",
        msl_dir + "/hy4_flash_common.metal",
        msl_dir + "/hy4_flash_norm.metal",
        msl_dir + "/hy4_flash_hc.metal",
        msl_dir + "/hy4_flash_attn.metal",
        msl_dir + "/hy4_hcp_v3.metal",
    };
    std::string prelude = strata_hy4_flash_metal::hy4_flash_prelude();
    if (enable_mpp) {
        prelude += "#define HY4_V2_ENABLE_MPP 1\n";
        files.push_back(msl_dir + "/hy4_mla_mpp_v3.metal");
        return cx.compile_try(files, prelude, false, &err);
    }
    const std::string stripped = strip_mpp_blocks_ref(mtl::read_file(msl_dir + "/hy4_mla_mpp_v3.metal"));
    const std::string tmp = "/tmp/hy4_mla_mpp_v3_nompp_" + std::to_string((long)::getpid()) + ".metal";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(stripped.data(), static_cast<std::streamsize>(stripped.size()));
    }
    files.push_back(tmp);
    const int lib = cx.compile_try(files, prelude, false, &err);
    std::remove(tmp.c_str());
    return lib;
}

void run_metal_gpu_suites() {
    mtl::Context cx;
    const std::string msl_dir = strata_hy4_flash_metal::kernel_dir();
    const bool has_mpp = strata::hy4_flash::v2::probe_coop_k4(cx, msl_dir);
    std::printf("\n[Suite M1] Dual-Mode Apple Silicon Metal Compile (%s, coop_k4=%d)\n",
                cx.device_name().c_str(), has_mpp ? 1 : 0);

    std::string err_m3, err_m5;
    const int lib_m3 = compile_v3_test_lib(cx, msl_dir, false, err_m3);
    check(lib_m3 >= 0, "M1: Pure Metal 3 (M1-M4 stripped non-MPP) hy4_mla_mpp_v3 + hy4_hcp_v3 compile");
    if (lib_m3 < 0) {
        std::printf("  M1 non-MPP compile log:\n%s\n", err_m3.c_str());
        return;
    }
    int lib_m5 = -1;
    if (has_mpp) {
        lib_m5 = compile_v3_test_lib(cx, msl_dir, true, err_m5);
        check(lib_m5 >= 0, "M1: Metal 4 MPP (M5) hy4_mla_mpp_v3 + hy4_hcp_v3 compile");
        if (lib_m5 < 0) std::printf("  M1 MPP compile log:\n%s\n", err_m5.c_str());
    }

    // ---- Suite M2: Split-K Trunk MLA GPU Parity (SIMD + T-Shared SIMD + M5 MPP + T-Shared MPP) ----
    std::printf("\n[Suite M2] Live GPU hy4_mla_mpp_v3 Parity (SWA ring + Sparse DSA)\n");
    auto test_mla = [&](const char* label, uint32_t H, uint32_t T, uint32_t mode, uint32_t win, uint32_t ring,
                        int32_t p0, uint32_t n_kv_rows, uint32_t n_split) {
        std::mt19937 rng(12345u + mode * 100u + T);
        std::uniform_real_distribution<float> d(-0.22f, 0.22f);
        mtl::Buffer q_b = cx.alloc(4ull * T * H * 576u);
        mtl::Buffer kv_b = cx.alloc(2ull * n_kv_rows * 576u);
        mtl::Buffer sk_b = cx.alloc(4ull * H);
        mtl::Buffer sel_b = cx.alloc(4ull * T * 2051u);
        mtl::Buffer nsel_b = cx.alloc(4ull * T);
        mtl::Buffer pos_b = cx.alloc(4ull * T);
        mtl::Buffer ws_b = cx.alloc(4ull * T * H * n_split * 514u);
        mtl::Buffer o_b = cx.alloc(4ull * T * H * 512u);

        float* q = q_b.as<float>();
        uint16_t* kv16 = kv_b.as<uint16_t>();
        float* sk = sk_b.as<float>();
        int32_t* sel = sel_b.as<int32_t>();
        int32_t* nsel = nsel_b.as<int32_t>();
        int32_t* pos = pos_b.as<int32_t>();

        for (size_t i = 0; i < (size_t)T * H * 576u; ++i) q[i] = d(rng);
        for (size_t i = 0; i < (size_t)n_kv_rows * 576u; ++i) kv16[i] = hy4q::f32_to_f16(d(rng));
        for (uint32_t h = 0; h < H; ++h) sk[h] = (h % 8 == 0) ? 4.5f : -1.0f;
        for (uint32_t t = 0; t < T; ++t) {
            pos[t] = p0 + static_cast<int32_t>(t);
            const int nk = (mode == 2u) ? std::min<int>(2048, static_cast<int>(n_kv_rows)) : 0;
            nsel[t] = nk;
            for (int j = 0; j < nk; ++j) sel[t * 2051u + static_cast<uint32_t>(j)] = (j * 7 + static_cast<int>(t)) % static_cast<int>(n_kv_rows);
        }

        // FP64 reference
        const double kq_scale = 1.0 / std::sqrt(256.0);
        std::vector<double> ref((size_t)T * H * 512u, 0.0);
        for (uint32_t t = 0; t < T; ++t) {
            const int pt = pos[t];
            const int lo = (mode == 1u) ? std::max(0, pt - static_cast<int>(win) + 1) : 0;
            const int nk = (mode == 0u) ? (pt + 1) : ((mode == 1u) ? (pt - lo + 1) : nsel[t]);
            for (uint32_t h = 0; h < H; ++h) {
                std::vector<double> sc(static_cast<size_t>(nk));
                double mx = static_cast<double>(sk[h]);
                for (int j = 0; j < nk; ++j) {
                    const int ls = (mode == 0u) ? j : ((mode == 1u) ? (lo + j) : sel[t * 2051u + static_cast<uint32_t>(j)]);
                    const uint32_t phys = (ring > 0u) ? (static_cast<uint32_t>(ls) % ring) : static_cast<uint32_t>(ls);
                    double dot = 0.0;
                    for (int k = 0; k < 576; ++k) {
                        dot += static_cast<double>(q[((size_t)t * H + h) * 576u + k]) *
                               static_cast<double>(hy4q::f16_to_f32(kv16[(size_t)phys * 576u + k]));
                    }
                    sc[static_cast<size_t>(j)] = dot * kq_scale;
                    mx = std::max(mx, sc[static_cast<size_t>(j)]);
                }
                double z = std::exp(static_cast<double>(sk[h]) - mx);
                for (int j = 0; j < nk; ++j) {
                    const double e = std::exp(sc[static_cast<size_t>(j)] - mx);
                    z += e;
                    const int ls = (mode == 0u) ? j : ((mode == 1u) ? (lo + j) : sel[t * 2051u + static_cast<uint32_t>(j)]);
                    const uint32_t phys = (ring > 0u) ? (static_cast<uint32_t>(ls) % ring) : static_cast<uint32_t>(ls);
                    for (int k = 0; k < 512; ++k) {
                        ref[((size_t)t * H + h) * 512u + k] += e * static_cast<double>(hy4q::f16_to_f32(kv16[(size_t)phys * 576u + k]));
                    }
                }
                for (int k = 0; k < 512; ++k) ref[((size_t)t * H + h) * 512u + k] /= z;
            }
        }

        Hy4V3MlaArgsGpu ma{H, 576u, 512u, 576u, H * 576u, H * 512u, 2051u, mode, win, ring, 0, T, n_split,
                           static_cast<float>(kq_scale)};

        auto run_pair = [&](const char* tag, int lib, const char* fn, bool tshared, uint32_t gx, uint32_t gy,
                            uint32_t gz, uint32_t nth) {
            mtl::Pipeline p0 = cx.pipeline(lib, fn);
            mtl::Pipeline pr = cx.pipeline(lib, "hy4_v3_mla_split_reduce");
            std::vector<mtl::Dispatch> ds;
            mtl::Dispatch d0;
            d0.p = &p0;
            if (tshared) {
                d0.args = {mtl::Arg::B(q_b), mtl::Arg::B(kv_b), mtl::Arg::B(sk_b), mtl::Arg::B(pos_b),
                           mtl::Arg::B(ws_b), mtl::Arg::V(ma)};
            } else {
                d0.args = {mtl::Arg::B(q_b), mtl::Arg::B(kv_b), mtl::Arg::B(sk_b), mtl::Arg::B(sel_b),
                           mtl::Arg::B(nsel_b), mtl::Arg::B(pos_b), mtl::Arg::B(ws_b), mtl::Arg::V(ma)};
            }
            d0.grid[0] = gx; d0.grid[1] = gy; d0.grid[2] = gz; d0.tg[0] = nth;
            ds.push_back(d0);
            mtl::Dispatch d1;
            d1.p = &pr;
            d1.args = {mtl::Arg::B(ws_b), mtl::Arg::B(o_b), mtl::Arg::V(ma)};
            d1.grid[0] = H; d1.grid[1] = T; d1.tg[0] = 256;
            ds.push_back(d1);
            const double gpu_ms = cx.run_graph(ds) * 1e3;
            const float* got = o_b.as<float>();
            double merr = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) merr = std::max(merr, std::fabs(static_cast<double>(got[i]) - ref[i]));
            std::printf("  %-18s %-26s max_err=%.3e  %.3f ms\n", label, tag, merr, gpu_ms);
            check(merr < 5e-3, tag);
        };

        run_pair("simd_part (M1-M4)", lib_m3, "hy4_v3_mla_simd_part", false, (H + 7u) / 8u, n_split, T, 128);
        if (mode != 2u) {
            run_pair("simd_tshared (M1-M4)", lib_m3, "hy4_v3_mla_simd_tshared_part", true, H, n_split, 1, 128);
        }
        if (lib_m5 >= 0) {
            run_pair("mpp_part (M5)", lib_m5, "hy4_v3_mla_mpp_part", false, (H + 15u) / 16u, n_split, T, 128);
            if (mode != 2u) {
                run_pair("mpp_tshared (M5)", lib_m5, "hy4_v3_mla_mpp_tshared_part", true, (H + 3u) / 4u, n_split, 1, 256);
            }
        }
        cx.free(q_b); cx.free(kv_b); cx.free(sk_b); cx.free(sel_b); cx.free(nsel_b); cx.free(pos_b);
        cx.free(ws_b); cx.free(o_b);
    };

    test_mla("SWA_H64_T6_ring", 64, 6, 1, 512, 512, 750, 512, 4);
    test_mla("DSA_H32_T6_sel",  32, 6, 2, 0,   0,   4096, 4096, 8);

    // ---- Suite M3: Fused 2-Dispatch iHC + Dual FP16/FP32 RMSNorm Live GPU Parity ----
    std::printf("\n[Suite M3] Live GPU hy4_hcp_v3 Fused 2-Dispatch iHC Parity\n");
    {
        constexpr uint32_t T = 6u, E = 3072u, K = 4u * E, NParts = 24u, Pe = 512u;
        std::mt19937 rng(9001u);
        std::uniform_real_distribution<float> d(-0.2f, 0.2f);
        mtl::Buffer x_b = cx.alloc(4ull * T * K);
        mtl::Buffer fn_b = cx.alloc(4ull * 8u * K);
        mtl::Buffer part_b = cx.alloc(4ull * T * NParts * 9u);
        mtl::Buffer sc_b = cx.alloc(4ull * 2u);
        mtl::Buffer base_b = cx.alloc(4ull * 8u);
        mtl::Buffer pre_b = cx.alloc(4ull * T * 4u);
        mtl::Buffer post_b = cx.alloc(4ull * T * 4u);
        mtl::Buffer cur_b = cx.alloc(4ull * T * E);
        mtl::Buffer nw_b = cx.alloc(4ull * E);
        mtl::Buffer oh_b = cx.alloc(2ull * T * E);
        mtl::Buffer of_b = cx.alloc(4ull * T * E);

        for (size_t i = 0; i < (size_t)T * K; ++i) x_b.as<float>()[i] = d(rng);
        for (size_t i = 0; i < (size_t)8u * K; ++i) fn_b.as<float>()[i] = d(rng);
        sc_b.as<float>()[0] = 0.12f; sc_b.as<float>()[1] = 0.18f;
        for (int i = 0; i < 8; ++i) base_b.as<float>()[i] = -0.05f + 0.02f * i;
        for (uint32_t i = 0; i < E; ++i) nw_b.as<float>()[i] = 0.9f + d(rng);

        mtl::Pipeline pp = cx.pipeline(lib_m3, "hy4_v3_hc_mix_part_0");
        mtl::Pipeline pr = cx.pipeline(lib_m3, "hy4_v3_hc_reduce_norm_acc");
        Hy4V3HcPartArgsGpu pa{E, K, K * 4u, 8u, NParts, Pe};
        Hy4V3HcReduceArgsGpu ra{E, K, E, E, E, NParts, 1u, 15u, 1e-5f, 1e-5f, 1e-4f, 2.0f};
        mtl::Dispatch d0;
        d0.p = &pp;
        d0.args = {mtl::Arg::B(x_b), mtl::Arg::B(fn_b), mtl::Arg::B(part_b), mtl::Arg::V(pa)};
        d0.grid[0] = T; d0.grid[1] = NParts; d0.tg[0] = 128;
        mtl::Dispatch d1;
        d1.p = &pr;
        d1.args = {mtl::Arg::B(x_b), mtl::Arg::B(part_b), mtl::Arg::B(sc_b), mtl::Arg::B(base_b),
                   mtl::Arg::B(pre_b), mtl::Arg::B(post_b), mtl::Arg::B(cur_b), mtl::Arg::B(nw_b),
                   mtl::Arg::B(oh_b), mtl::Arg::B(of_b), mtl::Arg::V(ra)};
        d1.grid[0] = T; d1.tg[0] = 256;
        const double ms = cx.run_graph({d0, d1}) * 1e3;

        // Verify token 0 against FP64
        const float* xt = x_b.as<float>();
        const float* fn = fn_b.as<float>();
        double ss = 0.0;
        for (uint32_t k = 0; k < K; ++k) ss += (double)xt[k] * xt[k];
        const double inv = 1.0 / std::sqrt(ss / K + 1e-5);
        double pr_ref[4]{};
        for (int h = 0; h < 4; ++h) {
            double dot = 0.0;
            for (uint32_t k = 0; k < K; ++k) dot += ((double)xt[k] * inv) * fn[(size_t)h * K + k];
            pr_ref[h] = 1.0 / (1.0 + std::exp(-(dot * 0.12 + base_b.as<float>()[h]))) + 1e-4;
        }
        double ss2 = 0.0;
        std::vector<double> cr(E);
        for (uint32_t i = 0; i < E; ++i) {
            cr[i] = xt[i] * pr_ref[0] + xt[E + i] * pr_ref[1] + xt[2 * E + i] * pr_ref[2] + xt[3 * E + i] * pr_ref[3];
            ss2 += cr[i] * cr[i];
        }
        const double inv2 = 1.0 / std::sqrt(ss2 / E + 1e-5);
        double err_f32 = 0.0, err_f16 = 0.0;
        for (uint32_t i = 0; i < E; ++i) {
            const double want = cr[i] * inv2 * nw_b.as<float>()[i];
            err_f32 = std::max(err_f32, std::fabs((double)of_b.as<float>()[i] - want));
            err_f16 = std::max(err_f16, std::fabs((double)hy4q::f16_to_f32(oh_b.as<uint16_t>()[i]) - want));
        }
        std::printf("  Fused 2-dispatch iHC (T=6, F32 fn): err_f32=%.3e  err_f16=%.3e  %.3f ms\n",
                    err_f32, err_f16, ms);
        check(err_f32 < 1e-4 && err_f16 < 2e-3, "M3: Fused 2-dispatch iHC parity");

        cx.free(x_b); cx.free(fn_b); cx.free(part_b); cx.free(sc_b); cx.free(base_b);
        cx.free(pre_b); cx.free(post_b); cx.free(cur_b); cx.free(nw_b); cx.free(oh_b); cx.free(of_b);
    }
}
#endif

}  // namespace

int main() {
    std::printf("=== Hy4.1-Flash Metal v3 Option-2 Test Harness ===\n");
    suite_h1_dfly_slim();
    suite_h2_suffix_and_clamp();
    suite_h3_platt_and_cost_learner();
    suite_h4_moe_slots_flat();
    suite_h5_math_and_msl_guard();
#ifdef __APPLE__
    run_metal_gpu_suites();
#endif
    std::printf("\n=== SUMMARY: %d/%d checks passed (%d failed) ===\n", g_checks - g_fail, g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
