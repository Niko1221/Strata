// engine/src/inkling2/hip/ink_hip_combo.h
// ink-all: the rules for combining the Inkling switches of ink-fuse (STRATA_INK_DEC_FUSE), ink-cap (GQA_SHARED, VERIFY_ECAP, DF2_KV_COST),
// ink-port1 (DEC_SPLITS) and ink-r2 (ROUTE_TRACE).  Pure host logic, no HIP calls: host test tests/core/ink_hip_combo_test.cpp.
//
// The backend uses the predicates below for its branch conditions, so the test checks the code that runs, not a copy of it.
//
//   attention of the one-token decode (forward_batch_chunk, generic path), first match wins:
//     GqaShared   gqa_decode_visit : GQA_SHARED, global visit, B == 1, not exact-rows, 24 q / 8 kv heads of 128   (replaces k3 split-KV part + reduce)
//     FusedSplit  fuse_attn_decode : DEC_FUSE bit 4, not taken by GqaShared, not (DEC_SPLITS > 4 on a global visit), B <= 64, tickets, head_dim 128
//     SplitDyn    DEC_SPLITS > 4 on a global visit
//     Split4      the shipped 4-split kernels
//   => DEC_FUSE bit 4 and GQA_SHARED never run on the same visit: bit 4 keeps the sliding-window visits (40 of 48) and the global visits of B = 2..4.
//   attention of a verify window (forward_tree_verify): GQA_SHARED for 2..16 rows on global visits, else the shipped kernels (DEC_FUSE never touches it).
//   VERIFY_ECAP acts in forward_tree_verify only; DEC_FUSE and ROUTE_TRACE act in forward_batch_chunk only: no overlap.
//   ink-fast: STRATA_INK_GFX11_FAST=1 is the five bits of STRATA_INK_FAST_{CHUNK,ATTN_SWA,ATTN_GLOBAL,LOOPCTRL,FLUSH} together (port1::kFastAll); the bundle takes the
//   Strix Halo state of the engine, which refuses GQA_SHARED / VERIFY_ECAP (their proof lines vanish).  The sub-switches alone leave those two allowed.
//   Every active fast bit prints its exactness class on the 'combination:' lines; the result is bit-exact only with FLUSH alone.
//   ROUTE_TRACE reads tk_i after the router (fused or not), before the MoE: the final top-8 for every DEC_FUSE router bit; not the tree verify.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <string>
#include <vector>

#include "ink_hip_cap.h"
#include "ink_hip_port1.h"

namespace strata::inkling2::combo {

namespace p1 = strata::inkling2::port1;

// one line of text per fast bit: what it changes (the startup line and the box scripts quote it)
inline const char* fast_bit_what(unsigned bit) noexcept {
    switch (bit) {
        case p1::kFastChunk: return "prefill chunk of STRATA_INK_GFX11_CHUNK rows (default 2048) and the dispatch-guard cap set to it; the shipped kernels, bigger batches";
        case p1::kFastAttnSwa: return "sliding-window visits of a contiguous single-slot prefill batch of >= 64 rows: fp16 WMMA flash kernel, fused norm-clip, fixed SWA ring (window + 64) with tail store";
        case p1::kFastAttnGlobal: return "global visits of the same batches: the same fp16 WMMA flash kernel";
        case p1::kFastLoopCtrl: return "the 3 attention loop controllers + post-norm in one launch for batches of <= 16 rows (decode step, verify window)";
        case p1::kFastFlush: return "the periodic stream flush of a prefill batch is an event record + query, not a synchronise";
        default: return "";
    }
}

inline bool gqa_decode_visit(bool gqa, bool is_swa, int B, bool exact_rows, bool geom_ok) noexcept {
    return gqa && !is_swa && B == 1 && !exact_rows && geom_ok;
}
inline bool gqa_verify_visit(bool gqa, bool is_swa, int B, bool exact_rows, bool geom_ok) noexcept {
    return gqa && !is_swa && !exact_rows && B >= 2 && B <= cap::kMaxRows && geom_ok;
}
// the bit-4 condition of forward_batch_chunk (the part inside the `B <= 4 || exact_rows` branch)
inline bool fuse_attn_decode(unsigned fuse, bool gqa_here, int dec_splits, bool is_swa, int B, bool tickets_ok, int head_dim) noexcept {
    return (fuse & p1::kFuseAttn) != 0 && !gqa_here && !(dec_splits > 4 && !is_swa) && B <= p1::kFuseMaxRows && tickets_ok && head_dim == 128;
}

enum class DecAttn { GqaShared, FusedSplit, SplitDyn, Split4, Other };
// which attention a one-token / small-batch decode visit runs (B <= 4 or exact rows: the 4-split family; B 5..: Other = the shipped batch kernels)
inline DecAttn decode_attn_path(bool gqa, bool geom_ok, unsigned fuse, int dec_splits, bool is_swa, int B, bool exact_rows, bool tickets_ok, int head_dim) noexcept {
    if (gqa_decode_visit(gqa, is_swa, B, exact_rows, geom_ok)) return DecAttn::GqaShared;
    if (!(B <= 4 || exact_rows)) return DecAttn::Other;
    if (fuse_attn_decode(fuse, false, dec_splits, is_swa, B, tickets_ok, head_dim)) return DecAttn::FusedSplit;
    if (dec_splits > 4 && !is_swa) return DecAttn::SplitDyn;
    return DecAttn::Split4;
}

struct Switches {
    unsigned fuse = 0;       // STRATA_INK_DEC_FUSE (after the ticket-buffer fallback)
    bool gqa = false;        // GQA_SHARED accepted
    int dec_splits = 4;
    int ecap = -1;           // VERIFY_ECAP accepted, -1 off
    double kv_cost = 0.0;
    bool trace = false;
    bool q8_trunk = false;   // STRATA_INK_Q8_TRUNK requested (ink-q8; LOSSY; the device gate may still refuse it)
    bool q8_unembed = false; // STRATA_INK_Q8_UNEMBED requested (ink-q8; LOSSY; a file whose unembedding is already <= 8 bit is left alone)
    unsigned fast = 0;       // port1::kFast* bits that are on (STRATA_INK_FAST_<NAME>, or all five for STRATA_INK_GFX11_FAST=1)
    bool fast_bundle = false;// ... because STRATA_INK_GFX11_FAST=1 was written
};
struct Resolved {
    unsigned fuse = 0;                 // the bit set that stays active
    bool bit_exact = true;             // output identical to the stock build (every active switch is bit-exact)
    std::vector<std::string> lines;    // startup lines, one per rule that fired (without the "[ink-hip] " prefix)
};

inline Resolved resolve(const Switches& s) {
    Resolved r;
    r.fuse = s.fuse & p1::kFuseAll;
    if (s.gqa && (r.fuse & p1::kFuseAttn) != 0)
        r.lines.push_back("combination rule: STRATA_INK_GQA_SHARED=1 replaces the split-KV part + reduce on the global visits of a one-token step and of 2..16-row verify windows: "
                          "STRATA_INK_DEC_FUSE bit 4 is not used there and stays on for the sliding-window visits and the global visits of 2..4-row batches");
    if (s.gqa && s.dec_splits > 4)
        r.lines.push_back("combination rule: STRATA_INK_GQA_SHARED=1 wins over STRATA_INK_DEC_SPLITS on a one-token step (global visits); DEC_SPLITS stays for 2..4-row batches");
    if (s.dec_splits > 4 && (r.fuse & p1::kFuseAttn) != 0)
        r.lines.push_back("combination rule: STRATA_INK_DEC_SPLITS>4 wins over STRATA_INK_DEC_FUSE bit 4 on the global visits (bit 4 stays on the sliding-window visits)");
    if (s.trace && (r.fuse & (p1::kFuseRouter | p1::kFuseRouterMix)) != 0)
        r.lines.push_back("combination rule: STRATA_INK_ROUTE_TRACE with STRATA_INK_DEC_FUSE bits 8/16: the trace is read after the fused router (final top-8 of every visit)");
    if (s.ecap >= 0 && r.fuse != 0)
        r.lines.push_back("combination rule: STRATA_INK_VERIFY_ECAP acts in the DFlash 2 verify window only; STRATA_INK_DEC_FUSE acts in the one-token / small-batch step only (no overlap)");
    if (s.q8_trunk && (r.fuse & p1::kFuseQkv) != 0)
        r.lines.push_back("combination rule: STRATA_INK_Q8_TRUNK=1 (LOSSY) takes the QKV projection of every one-token / <= 16-row visit that has a Q8 copy: STRATA_INK_DEC_FUSE bit 1 is not reached there "
                          "(it stays for prefill-size batches, which keep BF16)");
    if (s.q8_trunk || s.q8_unembed)
        r.lines.push_back("combination rule: STRATA_INK_Q8_TRUNK / STRATA_INK_Q8_UNEMBED (LOSSY weight quantisation; Q8_TRUNK=" + std::string(s.q8_trunk ? "1" : "0") + ", Q8_UNEMBED=" + std::string(s.q8_unembed ? "1" : "0") +
                          "): the output changes slightly; verify windows use the same Q8 weights as one-token steps (row-independent kernels)");
    if (s.fast != 0) {
        for (int i = 0; i < 5; ++i) {
            if ((s.fast & p1::kFastBitOf[i]) == 0u) continue;
            r.lines.push_back(std::string("combination: STRATA_INK_FAST_") + p1::kFastNameOf[i] + " = " + p1::fast_class_name(p1::kFastClassOf[i]) + ": " + fast_bit_what(p1::kFastBitOf[i]));
        }
        if (s.fast_bundle)
            r.lines.push_back("combination rule: STRATA_INK_GFX11_FAST=1 is the five STRATA_INK_FAST_* bits together (" + std::to_string(s.fast) +
                              ") and takes the Strix Halo state of the engine: STRATA_INK_GQA_SHARED and STRATA_INK_VERIFY_ECAP are refused (off); "
                              "the STRATA_INK_FAST_* switches written one by one leave them allowed");
        if ((s.fast & (p1::kFastAttnSwa | p1::kFastAttnGlobal)) != 0 && s.dec_splits > 4)
            r.lines.push_back("combination rule: STRATA_INK_FAST_ATTN_* acts on prefill batches of >= 64 rows only; STRATA_INK_DEC_SPLITS acts on one-token steps (no overlap)");
        if ((s.fast & p1::kFastLoopCtrl) != 0 && (r.fuse & (p1::kFuseQkv | p1::kFuseKvSconv | p1::kFuseAttn | p1::kFuseRouter | p1::kFuseRouterMix | p1::kFuseMoeTail)) != 0)
            r.lines.push_back("combination rule: STRATA_INK_FAST_LOOPCTRL fuses the loop controllers before the attention; STRATA_INK_DEC_FUSE fuses the launches after them (both can be on)");
    }
    r.bit_exact = !(s.gqa || s.ecap >= 0 || s.dec_splits > 4 || s.q8_trunk || s.q8_unembed || !p1::fast_bits_exact(s.fast));
    r.lines.push_back(std::string("combination: bit-exact against the stock build = ") + (r.bit_exact ? "yes (only exact DEC_FUSE bits and the FLUSH bit, if any)" : "NO (a lossy, reordering or unverified switch is on: compare by greedy agreement / KL, not by hash)"));
    return r;
}

}  // namespace strata::inkling2::combo
