// src/q4lite/q4_mtp_reserve.hpp - the card memory a start with the MTP drafter must keep free of experts, computed from the settings actually chosen (chunk, context, --parallel slots), and the
// ladder the engine walks when the card cannot hold it: fewer slots, then a smaller chunk, then no drafter.  No GPU here (unit test: tests/q4lite/q4_mtp_reserve_test.cpp).
//
// The experts take the card down to --vram-reserve; everything the run allocates afterwards comes out of that reserve:
//   the drafter's weights (203 MiB) and experts (254 MiB), its scratch + KV (Q4Mtp::init), the verify-window graphs, the forward graphs and the engine's prefill workspace (gdn / int8 GEMM), the
//   driver's own pages.  The old fixed 1000 MiB was measured with chunk 256 and a short context on a 12 GB RTX 3060.  Measured since (engine 0.1.75.1, Linux, CUDA 12.8, int8 KV, the Control's argv):
//   - the drafter's scratch + KV is exact (the engine prints "MTP: ... scratch + KV N MiB"): 140 MiB at chunk 256 / context 8192, 309 at 256 / 131072, 472 at 1024 / 8192, 641 at 1024 / 131072,
//     849 at 256 / 524288, 1181 at 1024 / 524288 = 140 + 0.4323 MiB per chunk token above 256 + 0.001374 MiB per context token above 8192;
//   - the rest was found by lowering --vram-reserve until a start with a 1085 and a 16384 token request failed (the least reserve that ran, with the drafter's scratch + KV subtracted):
//     RTX 4090 Balanced, chunk 1024: 1350 - 641 = 709; chunk 768: 1175 - 531 = 644; chunk 512: 1050 - 420 = 630; RTX 4060 Ti 16 GB Ultra, chunk 512: 1150 - 420 = 730;
//     RTX 3060 12 GB Balanced, chunk 256: 1100 - 309 = 791  (that is the weights and experts 457 + graphs and workspace 170 - 335: more on the cards whose experts live in RAM).
// So: reserve = scratch + KV + 457 + graphs (350 + 0.07 MiB per chunk token above 256) + slots + a safety margin.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr double kMtpWeightsMib = 203.0 + 254.0;   // the drafter's weights and its experts (printed by "MTP: weights 203 MiB, experts 254 MiB")
constexpr double kMtpWeightsQ8Mib = 54.0 + 254.0 + 52.0; // Q8_G64 MTP trunk (54 MiB) + experts (254 MiB) + BPE Q4_G64 draft head (52 MiB)
constexpr double kMtpGraphsMib = 350.0;            // verify-window graphs, forward graphs, prefill workspace at chunk 256 (worst measured card: 335)
constexpr double kMtpGraphsPerTokenMib = 0.07;     // the same, per chunk token above 256 (measured slope 0.5 MiB per token in all, 0.4323 of it the drafter's scratch)
constexpr double kMtpSlotMib = 300.0;            // per --parallel slot beyond the first, kept free after the experts (RTX 5090 Ultra, chunk 1024: --parallel 3 needs 1450 - 1600 MiB, --parallel 1 runs with 1000: 225 - 300 per slot)
constexpr double kMtpMarginMib = 143.0;            // safety margin: the tightest measured card (RTX 3060) ran with 50 MiB to spare at 1150, this keeps about 100 MiB

// STRATA_HALO_Q4 fast form takes a 4096-token prefill chunk (q4_main.cpp, CHUNK4K).  The workspaces it allocates lazily AFTER the experts (halo_q8_quant buffers, the dense_gemm splits, the int8
// prefill scratch) are not in the measurements above (chunk <= 1024, CUDA): MiB per chunk token above 256, to be added to the reserve through the `lazy_per_token_mib` argument of q4_mtp_plan (0 = the stock plan).
// REVIEW-STRIX M4; calibrated on the Strix Halo (phaseA-tests/rel0176/gate-strix/RESULTS.md).
constexpr double kHaloLazyPerTokenMib = 0.5;

// MiB of the drafter's scratch + KV (Q4Mtp::init) for a prefill chunk of `chunk` tokens and a context of `ctx` tokens.
inline double q4_mtp_arena_mib(int chunk, long long ctx) {
    const double c = static_cast<double>(std::max(chunk, 16)), x = static_cast<double>(std::max<long long>(ctx, 4));
    return 140.0 + 0.4323 * (c - 256.0) + 0.001374 * (x - 8192.0);
}

// The VRAM reserve (MiB) a start with the MTP drafter needs: never below the old fixed 1000.
inline uint64_t q4_mtp_reserve_mib(int chunk, long long ctx, int slots = 1, double lazy_per_token_mib = 0.0) {
    const double extra_chunk = std::max(0.0, static_cast<double>(chunk) - 256.0) * (kMtpGraphsPerTokenMib + lazy_per_token_mib);
    const double r = std::ceil(q4_mtp_arena_mib(chunk, ctx) + kMtpWeightsMib + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(1000.0, r));
}

// Whether Q4Mtp::load and the startup reserve planner use the Q8_G64 trunk + Q4_G64 shortlist head (single predicate so reserve sizing and allocation never diverge).
#define Q4_MTP_HAS_Q8_TRUNK_PRED 1
inline constexpr bool q4_mtp_use_q8_trunk(int halo_mode, bool bw_mtp_q8) {
    return halo_mode == 0 && bw_mtp_q8;
}

// Lazy gdn_chunk prefill workspace (src/prefill/gdn_chunk.cu Ws::ensure: A + P + gcum for ceil(chunk / 64) chunks at HV = 32, CH = 64) above the chunk=256 baseline.
inline uint64_t q4_gdn_chunk_ws_mib(int chunk, int hv = 32) {
    const uint64_t n_chunks = static_cast<uint64_t>((std::max(chunk, 64) + 63) / 64);
    const uint64_t bytes = n_chunks * static_cast<uint64_t>(std::max(hv, 1)) * (2ull * 64ull * 64ull + 64ull) * sizeof(float);
    return (bytes + (1ull << 20) - 1) >> 20;
}
inline uint64_t q4_gdn_chunk_ws_extra_mib(int chunk, int hv = 32) {
    const uint64_t base = q4_gdn_chunk_ws_mib(256, hv);
    const uint64_t cur = q4_gdn_chunk_ws_mib(chunk, hv);
    return cur > base ? (cur - base) : 0;
}

// Blackwell Q8_G64 MTP reserve (replaces 203 MiB FP32 trunk with 54 MiB Q8_G64 + 52 MiB Q4_G64 shortlist head, plus lazy gdn_chunk workspace above chunk 256).
inline uint64_t q4_mtp_reserve_mib_bw(int chunk, long long ctx, int slots, bool q8_trunk, double lazy_per_token_mib = 0.0) {
    if (!q8_trunk) return q4_mtp_reserve_mib(chunk, ctx, slots, lazy_per_token_mib);
    const double extra_chunk = std::max(0.0, static_cast<double>(chunk) - 256.0) * (kMtpGraphsPerTokenMib + lazy_per_token_mib)
                             + static_cast<double>(q4_gdn_chunk_ws_extra_mib(chunk));
    const double r = std::ceil(q4_mtp_arena_mib(chunk, ctx) + kMtpWeightsQ8Mib + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(850.0, r));
}

// NVIDIA DFlash2 reserve: DF2P pack blob (~387 MiB for bf16-selector q4_0 pack, ~213 MiB for selq4 pack) +
// 5-layer 2K KV rings (10 MiB) + block/head scratch (~22 MiB) + BwGpuSuffixIndex (4 MiB) + upload tile staging (12 MiB)
// + 5 block-input tap rows per prefill chunk token (5 * 2048 * 4 B = 0.04 MiB/tok), plus verify-window graphs, gdn_chunk workspace above chunk 256, and margin.
constexpr uint64_t kDflash2DefaultPackMib = 390;
constexpr double kDflash2ScratchMib = 48.0;
constexpr double kDflash2TapPerTokenMib = 0.04;

// Additional VRAM (MiB) needed by Q4Dflash2 + Q4Dflash2Runner on top of an already-sized MTP reserve (which already holds graphs and margin).
inline uint64_t q4_dflash2_extra_mib(int chunk, uint64_t pack_mib = kDflash2DefaultPackMib) {
    const double c = static_cast<double>(std::max(chunk, 16));
    const double p = static_cast<double>(std::max<uint64_t>(pack_mib, 64));
    return static_cast<uint64_t>(std::ceil(p + kDflash2ScratchMib + kDflash2TapPerTokenMib * c));
}

inline uint64_t q4_dflash2_reserve_mib(int chunk, int slots = 1, uint64_t pack_mib = kDflash2DefaultPackMib, double lazy_per_token_mib = 0.0) {
    const double c = static_cast<double>(std::max(chunk, 16));
    const double p = static_cast<double>(std::max<uint64_t>(pack_mib, 64));
    const double extra_chunk = std::max(0.0, c - 256.0) * (kMtpGraphsPerTokenMib + lazy_per_token_mib)
                             + static_cast<double>(q4_gdn_chunk_ws_extra_mib(chunk));
    const double r = std::ceil(p + kDflash2ScratchMib + kDflash2TapPerTokenMib * c + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + kMtpMarginMib);
    return static_cast<uint64_t>(std::max(720.0, r));
}

inline uint64_t q4_dflash2_resident_mib(int chunk, int slots = 1, uint64_t pack_mib = kDflash2DefaultPackMib, double lazy_per_token_mib = 0.0) {
    return static_cast<uint64_t>(3300.0 + 0.72 * chunk + 350.0 * std::max(0, slots - 1)) + q4_dflash2_reserve_mib(chunk, slots, pack_mib, lazy_per_token_mib);
}

struct Q4Dflash2Plan {
    int chunk = 256;
    uint64_t reserve_mib = 720;
    bool drop_df2 = false;
    std::vector<std::string> notes;
};

inline Q4Dflash2Plan q4_dflash2_plan(uint64_t free_mib, uint64_t model_mib, int chunk, bool chunk_explicit, uint64_t user_reserve_mib,
                                     uint64_t pack_mib = kDflash2DefaultPackMib, double lazy_per_token_mib = 0.0) {
    Q4Dflash2Plan p;
    p.chunk = chunk;
    auto line = [&](const std::string& s) { p.notes.push_back(s); };
    if (!chunk_explicit && p.chunk > 256 && free_mib > 0 && free_mib < model_mib + 1500) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (the model does not fit the card's " + std::to_string(free_mib) + " MiB free memory: a bigger chunk would cost experts on the card)");
        p.chunk = 256;
    }
    auto fits = [&](int c) { return free_mib == 0 || q4_dflash2_resident_mib(c, 1, pack_mib, lazy_per_token_mib) <= free_mib; };
    if (!fits(p.chunk) && !chunk_explicit) {
        int c = p.chunk;
        while (c > 256 && !fits(c)) c /= 2;
        if (c < p.chunk) { line("prefill chunk " + std::to_string(p.chunk) + " -> " + std::to_string(c) + " (the card's " + std::to_string(free_mib) + " MiB free memory is short for the DFlash2 drafter)"); p.chunk = c; }
    }
    if (!fits(p.chunk)) {
        line("DFlash2 drafter off (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold it beside the trunk at chunk " + std::to_string(p.chunk) + ")");
        p.drop_df2 = true;
        return p;
    }
    p.reserve_mib = std::max<uint64_t>(user_reserve_mib, q4_dflash2_reserve_mib(p.chunk, 1, pack_mib, lazy_per_token_mib));
    if (p.reserve_mib > user_reserve_mib)
        line("VRAM reserve " + std::to_string(user_reserve_mib) + " -> " + std::to_string(p.reserve_mib) + " MiB for the DFlash2 drafter (prefill chunk " + std::to_string(p.chunk) + ", pack " + std::to_string(pack_mib) + " MiB)");
    return p;
}

// What must stay on the card besides the experts: the dense trunk and the engine's own buffers (measured on a 4090: 3273 MiB + 0.72 MiB per chunk token, about 350 MiB per extra slot) plus the reserve.
inline uint64_t q4_mtp_resident_mib(int chunk, long long ctx, int slots, double lazy_per_token_mib = 0.0) {
    return static_cast<uint64_t>(3300.0 + 0.72 * chunk + 350.0 * std::max(0, slots - 1)) + q4_mtp_reserve_mib(chunk, ctx, slots, lazy_per_token_mib);
}

// STRATA_RDNA23's staged prefill experts (q4_engine.cu ensure_pf_stage): a VRAM stage buffer of `stage_mib` (STRATA_RDNA23_PF_STAGE_MB, default 160, at least 32) and the
// per-expert slab pointers (40 layers x 256 experts x 8 B: under 1 MiB), taken on the first prompt chunk of 16+ tokens, AFTER the experts took the card down to the reserve.
// Not one of the things the reserve above was measured for, so it comes on top of it: without it a 128K int8-KV start with the drafter kept only the 128 MiB stage
// headroom for KV growth and the prompt workspace.
inline uint64_t q4_rdna23_stage_reserve_mib(int stage_mib) { return static_cast<uint64_t>(std::max(32, stage_mib)) + 1; }

struct Q4MtpPlan {
    int chunk = 256;
    int slots = 1;
    uint64_t reserve_mib = 1000;
    bool drop_mtp = false;
    std::vector<std::string> notes;   // one line for each step the ladder took
};

// free_mib: the card's free memory before the engine allocates anything; model_mib: the size of the model file; chunk_explicit: --chunk / --max-tokens was given (it wins, until the last step);
// user_reserve_mib: the --vram-reserve in effect (a larger value wins).
// slots_small_chunk: the tier decodes slower with the drafter, --parallel slots and a chunk above 256 (measured on the Ultra tier, RTX 5090, 100 % of the experts on the card, --parallel 3: decode 193 tok/s
// at chunk 512 and 1024, 231 at chunk 256 and with one slot at any chunk; Compact and Balanced do not show it).
inline Q4MtpPlan q4_mtp_plan(uint64_t free_mib, uint64_t model_mib, int chunk, bool chunk_explicit, long long ctx, int slots, uint64_t user_reserve_mib, bool slots_small_chunk = false, double lazy_per_token_mib = 0.0) {
    Q4MtpPlan p;
    p.chunk = chunk;
    p.slots = std::max(1, slots);
    auto line = [&](const std::string& s) { p.notes.push_back(s); };
    if (!chunk_explicit && slots_small_chunk && p.slots > 1 && p.chunk > 256) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (--parallel " + std::to_string(p.slots) + " with the drafter decodes slower on this tier with a bigger chunk)");
        p.chunk = 256;
    }
    // with the drafter a bigger chunk costs experts on the card (its scratch, its graphs and the engine's buffers all grow with it): when the model does not fit the card with 1.5 GiB to spare, part of
    // the experts live in RAM anyway and every expert kept on the card is worth more than the faster prompt (RTX 4090 Ultra: chunk 1024 keeps 74.8 % of the experts on the card, 256 keeps 78.5 %)
    if (!chunk_explicit && p.chunk > 256 && free_mib > 0 && free_mib < model_mib + 1500) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (the model does not fit the card's " + std::to_string(free_mib) + " MiB free memory: a bigger chunk would cost experts on the card)");
        p.chunk = 256;
    }
    auto fits = [&](int c, int s) { return free_mib == 0 || q4_mtp_resident_mib(c, ctx, s, lazy_per_token_mib) <= free_mib; };
    if (!fits(p.chunk, p.slots)) {   // 1. fewer slots
        int s = p.slots;
        while (s > 1 && !fits(p.chunk, s)) --s;
        if (s < p.slots) { line("parallel " + std::to_string(p.slots) + " -> " + std::to_string(s) + " (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold more slots with the drafter)"); p.slots = s; }
    }
    if (!fits(p.chunk, p.slots) && !chunk_explicit) {   // 2. a smaller chunk
        int c = p.chunk;
        while (c > 256 && !fits(c, p.slots)) c /= 2;
        if (c < p.chunk) { line("prefill chunk " + std::to_string(p.chunk) + " -> " + std::to_string(c) + " (the card's " + std::to_string(free_mib) + " MiB free memory is short for the drafter)"); p.chunk = c; }
    }
    if (!fits(p.chunk, p.slots)) {   // 3. no drafter
        line("MTP drafter off (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold it beside the trunk at chunk " + std::to_string(p.chunk) + ")");
        p.drop_mtp = true;
        return p;
    }
    p.reserve_mib = std::max<uint64_t>(user_reserve_mib, q4_mtp_reserve_mib(p.chunk, ctx, p.slots, lazy_per_token_mib));
    if (p.reserve_mib > user_reserve_mib)
        line("VRAM reserve " + std::to_string(user_reserve_mib) + " -> " + std::to_string(p.reserve_mib) + " MiB for the MTP drafter (prefill chunk " + std::to_string(p.chunk) + ", context " + std::to_string(ctx) + ", " +
             std::to_string(p.slots) + " slot" + (p.slots > 1 ? "s" : "") + ")");
    return p;
}

}  // namespace strata::q4lite
