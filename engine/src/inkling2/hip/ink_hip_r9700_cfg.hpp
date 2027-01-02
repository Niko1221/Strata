// engine/src/inkling2/hip/ink_hip_r9700_cfg.hpp
// Configuration & strict per-ordinal hardware gate for AMD Radeon AI PRO R9700 32GB (gfx1201).
// The master switch STRATA_INK_R9700 is ON by default (kDefaultOn = true): a verified R9700 then runs the 0.2.23 set (FP8 prompt rows, fused RelPos attention, chunk 8192 at one slot (with a VRAM guard),
// 2048 at 2..15 and 512 from 16 slots, as 0.2.23 ran, the shipped DFlash 2 and MoE kernels, candidate rows from 2 slots up). The fast kernel set (Q8 trunk, GQA4 attention, K-coalesced MoE, Q4 unembed screen, DFlash 2 fast path, CODA_SF4, chunk 16384) is opt-in:
// --fast-kernels, STRATA_INK_FAST_KERNELS=1, or STRATA_INK_R9700=1 written out (the older name); answers differ slightly. STRATA_INK_R9700=0 turns every R9700 kernel off
// (zero HIP calls, zero behavior change), STRATA_INK_R9700_EXACT=1 is the lossless form. Every other card refuses silently. Each sub-switch has its own default, written in
// resolve_config(): the second argument of parse_env_truthy is true (on by default), false (opt-in) or F (on in the fast kernel set only). "FAST only" on a field below
// means the switch is not used in EXACT mode, not that it is on by default.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/hip_uma_guard.hpp"

namespace strata::inkling2::hip::r9700 {

struct Config {
    bool enabled = false;        // Master gate passed (env ON + verified real R9700 32GB on this ordinal)
    bool exact = false;          // STRATA_INK_R9700_EXACT=1 -> 100% lossless bit-identical to OFF at temp=0
    bool fp8_trunk = false;      // FAST only: per-row FP8_E4M3FN dense trunk + 383 TF wmma_fp8_f32 / hipBLASLt FP8. Dead when the Q8 trunk built (q8_trunk_ready): the BF16 trunk it would convert is freed, so this is only the fallback
    bool fp8_moe = false;        // FAST only: native gfx1201 wmma_fp8_f32 SF4/MX8 MoE + BM=16 persistent queue
    bool tree_fp8_moe = false;   // FAST only: double-buffered BM=16 FP8 WMMA MoE in forward_tree_verify (B=2..16)
    bool fp8_decode = false;     // FAST only: the FP8 trunk and FP8 MoE also run for B <= 16 (decode / verify rows); off = they run for prompt reading (B > 16) only, decode keeps the shipped kernels
    bool fused_rel_attn = false; // FAST only: fused d_rel=16 wmma_f16 inside FlashAttn (deletes 1.61 GiB sc_rel_bias_)
    bool fixed_swa_ring = false; // Opt-in (STRATA_INK_R9700_FIXED_SWA=1, FAST only, KLD 0.0144 at width 16): ring = window, no margin. Never on in EXACT
    bool nt_mall = false;        // Non-temporal load_u128_nt expert streams (64 MiB MALL bypass; lossless)
    bool spec_opt = false;       // WinPath16 (M=16), INT4 screen head, PLD+tool spine, on-GPU sampled tree, C64 bspec
    bool async_ckpt = false;     // Single-pass prefill + async prompt checkpoint + BCO prewarm + radix prefix
    bool cand_rows = false;      // On-GPU exact top-128 candidate rows (eliminates 51 MB D2H logits at C64)
    bool q8_trunk = false;       // FAST only: outlier-protected Q8_g32 + exact Col-2027 trunk (wmma_i8_k32 / sdot4)
    bool q6_trunk = false;       // FAST only: MSE-clipped Q6_g32 + exact Col-2027 trunk on non-tapped layers (B <= 4)
    bool q5_trunk = false;       // FAST only: MSE-clipped Q5_g32 + exact Col-2027 on non-tapped qkvrg (B <= 4)
    bool q5_wo = false;          // FAST only: MSE-clipped Q5_g32 on non-tapped wo_ud [2304, 3072] (B <= 4)
    bool w2_1exp = false;        // FAST only: single-wave 1-expert-per-CTA Block=64 MoE w2 at B <= 2
    bool mall_pin = false;       // FAST only: non-temporal streaming on cold B<=4 weights to pin hot core in 64 MiB MALL
    bool sf4_trunk = false;      // Opt-in only: SF4_g16 + exact Col-2027 skinny GEMV trunk on non-tapped layers (B <= 16)
    bool q4_gvwo = false;        // Opt-in only: MSE-clipped INT4_g32 + exact Col-2027 on gate_attn/wv_dv/wo_ud of non-tapped layers (B <= 16)
    bool q4_gatea = false;       // Opt-in only: MSE-clipped INT4_g32 + exact Col-2027 on gate_attn ONLY of non-tapped layers (B <= 16)
    bool coda_sf4 = false;       // Opt-in only: load-time MX8 -> SF4 transcode on non-tapped coda layers L20..22
    bool gqa4_attn = false;      // FAST only: GQA-4 shared-KV prefill / decode / tree FlashAttn + fused RelPos
    bool kcoal_moe = false;      // FAST only: hybrid K-coalesced m_e<=8 active-expert MoE + per-32 FP8 WMMA MoE
    bool q4_screen = false;      // FAST only: full-200K Q4_g32 unembed screen (2 candidates per 832-id slice, 512 in all) + S6_K rescore of those. Greedy rows and drafting only: a sampling row takes the exact rows
    bool df2_fast = false;       // FAST only: R9700 DFlash 2 fast path (concat wg/wu, v_perm SF4, Q4 head, C64 batch)
    int  prefill_chunk = 0;      // FAST prefill chunk: 16384 for one user (was 8192 in 0.2.23), 2048 for --parallel 2.. unless STRATA_INK_R9700_CHUNK is set (then up to 16384 at >= 16). DEFAULT set: 8192 / 2048 / 512 at 1 / 2..15 / 16+ slots (backend rule, VRAM guard at one slot after the load). EXACT: 0 = the baseline 512
    int  bspec_k = 2;            // Batched C64 lookahead K in {1, 2}
    bool fast_kernels = false;   // The opt-in fast kernel set was asked for (--fast-kernels / STRATA_INK_FAST_KERNELS=1, or STRATA_INK_R9700=1 as its older name): the six switches below default to ON
    bool v2 = false;             // The new fast code paths (ink_hip_r9700_v2.hip.h) may run: fast_kernels, or one of Q8_TRUNK / GQA4 / KCOAL_MOE / Q4_SCREEN / DF2_FAST / CODA_SF4 set to 1 by hand
    bool is_r9700_32g = false;   // True on verified 32 GB R9700; false on 8-16 GB discrete RDNA4 (RX 9060 / RX 9070 / RX 9070 XT)
};

namespace detail {

inline bool parse_env_truthy(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

inline bool env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0');
}

inline int parse_env_int(const char* name, int default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    return std::atoi(v);
}

// The master switch is on by default for a verified R9700 (gfx1201, >= 28 GiB, name R9700; every other card refuses silently); STRATA_INK_R9700=0 turns it off, STRATA_INK_R9700_EXACT=1 asks
// for the exact form. What the DEFAULT set contains (the 0.2.23 set): the FP8 trunk and FP8 MoE for prompt rows only (the layers the drafter taps and the drafter's window before the prompt's
// end stay exact; STRATA_INK_R9700_FP8_TAIL defaults to 2304), the fused RelPos attention, prefill chunk 8192 at one slot, 2048 at 2..15, and 512 per step from 16 slots (the backend's rule, which
// also drops the one-slot chunk to 512 when the free VRAM after start-up is under its extra scratch plus 2 GiB; a written-out STRATA_INK_R9700_CHUNK always wins), exact verify rows for
// the drafter, on-GPU candidate rows from 2 slots up (CAND: off at one slot, on at 2 and more and in the fast set; the backend sets it). Everything else (FIXED_SWA, NT_MALL, ASYNC_CKPT, FP8 decode rows) is opt-in. The FAST KERNEL SET (--fast-kernels, STRATA_INK_FAST_KERNELS=1, STRATA_INK_R9700=1) adds Q8_TRUNK, GQA4,
// KCOAL_MOE, Q4_SCREEN, DF2_FAST and CODA_SF4 (each of them can also be switched on by hand), prefill chunk 16384 (2048 at 2 and more users; STRATA_INK_R9700_CHUNK set explicitly is honored up to
// 16384) and FP8_TAIL 0 (the drafter's tap window then reads FP8 prompt rows too). STRATA_INK_R9700_FP8_TRUNK does nothing while the Q8 trunk is built (its BF16 weights are freed).
inline constexpr bool kDefaultOn = true;

inline bool master_explicit() noexcept {
    return env_set("STRATA_INK_R9700");
}

inline bool master_env_on() noexcept {
    static const bool on = parse_env_truthy("STRATA_INK_R9700", kDefaultOn);
    return on;
}

// The opt-in fast kernel set (owner 2026-11-30): --fast-kernels sets STRATA_INK_FAST_KERNELS=1; STRATA_INK_R9700=1 written out is the older name of the same request.
// With neither, a verified R9700 runs exactly what 0.2.23 ran by default (FP8 prompt rows, fused RelPos attention, chunk 8192, the shipped DFlash 2 and MoE kernels).
inline bool fast_kernels_env_on() noexcept {
    static const bool on = parse_env_truthy("STRATA_INK_FAST_KERNELS", false) || (env_set("STRATA_INK_R9700") && parse_env_truthy("STRATA_INK_R9700", false));
    return on;
}

inline bool exact_env_on() noexcept {
    static const bool on = parse_env_truthy("STRATA_INK_R9700_EXACT", false);
    return on;
}

// Per-ordinal 0..15 hardware verification cache: 0 = unchecked, 1 = verified R9700, -1 = refused
inline std::atomic<int8_t>& ordinal_state(int dev) noexcept {
    static std::atomic<int8_t> st[16]{};
    return st[dev & 15];
}

inline std::atomic<int8_t>& ordinal_warned(int dev) noexcept {
    static std::atomic<int8_t> w[16]{};
    return w[dev & 15];
}

}  // namespace detail

// Fast zero-HIP-call check when master switch is OFF.
inline bool master_requested() noexcept {
    return detail::master_env_on();
}

// Per-ordinal hardware verification for discrete RDNA4 (gfx1200/gfx1201):
//   returns 2 = verified 32 GB R9700 (gfx1201, >= 28 GiB, >= 28 WGPs/CUs, name contains "R9700")
//   returns 1 = verified discrete RDNA4 (gfx1200 RX 9060 / gfx1201 RX 9070 / RX 9070 XT, >= 7 GiB)
//   returns 0 = not eligible (RDNA3/3.5/2 or integrated)
inline int classify_rdna4_device(int dev) noexcept {
    if (!detail::master_env_on()) return 0;
    if (dev < 0 || dev >= 16) return 0;
    int8_t s = detail::ordinal_state(dev).load(std::memory_order_acquire);
    if (s != 0) return s > 0 ? static_cast<int>(s) : 0;

    hipDeviceProp_t dp{};
    if (hipGetDeviceProperties(&dp, dev) != hipSuccess) {
        (void)hipGetLastError();
        detail::ordinal_state(dev).store(-1, std::memory_order_release);
        if (detail::master_explicit() && detail::ordinal_warned(dev).exchange(1, std::memory_order_acq_rel) == 0) {
            std::fprintf(stderr, "[ink-hip] STRATA_INK_R9700=1 ignored on GPU %d: hipGetDeviceProperties failed; running baseline\n", dev);
        }
        return 0;
    }

    const bool is_gfx1201 = strata::hip_uma::arch_is_exact(dp.gcnArchName, "gfx1201");
    const bool is_gfx1200 = strata::hip_uma::arch_is_exact(dp.gcnArchName, "gfx1200");
    const bool arch_ok = is_gfx1201 || is_gfx1200;
    const bool discrete_ok = (dp.integrated == 0);
    // ROCm reports WGP count (16..32 on RDNA4) or CU count (32..64).
    const bool r9700_32g = is_gfx1201 && discrete_ok && (dp.multiProcessorCount >= 28) &&
                           (static_cast<uint64_t>(dp.totalGlobalMem) >= (28ULL << 30)) &&
                           (std::strstr(dp.name, "R9700") != nullptr);
    const bool rdna4_discrete = arch_ok && discrete_ok && (dp.multiProcessorCount >= 14) &&
                                (static_cast<uint64_t>(dp.totalGlobalMem) >= (7ULL << 30));

    const int8_t cls = r9700_32g ? 2 : (rdna4_discrete ? 1 : -1);
    detail::ordinal_state(dev).store(cls, std::memory_order_release);
    if (cls < 0 && detail::master_explicit() && detail::ordinal_warned(dev).exchange(1, std::memory_order_acq_rel) == 0) {
        std::fprintf(stderr,
                     "[ink-hip] STRATA_INK_R9700=1 ignored on GPU %d (%s, arch=%s, mp=%d, mem=%.1f GiB): "
                     "requires discrete RDNA4 (gfx1200/gfx1201); running baseline\n",
                     dev, dp.name, dp.gcnArchName, dp.multiProcessorCount,
                     static_cast<double>(dp.totalGlobalMem) / 1073741824.0);
    }
    return cls > 0 ? static_cast<int>(cls) : 0;
}

inline bool device_is_verified_r9700(int dev) noexcept {
    return classify_rdna4_device(dev) > 0;
}

inline Config resolve_config(int dev, bool ep2_active, int peer_dev) noexcept {
    Config cfg{};
    if (!detail::master_env_on()) return cfg;
    const int cls = classify_rdna4_device(dev);
    if (cls <= 0) return cfg;
    if (ep2_active && classify_rdna4_device(peer_dev) <= 0) {
        if (detail::master_explicit() && detail::ordinal_warned(dev).exchange(1, std::memory_order_acq_rel) == 0) {
            std::fprintf(stderr, "[ink-hip] STRATA_INK_R9700=1 ignored under heterogeneous EP2 (GPU %d + GPU %d); running baseline\n",
                         dev, peer_dev);
        }
        return cfg;
    }

    cfg.enabled = true;
    cfg.is_r9700_32g = (cls == 2);
    cfg.exact = detail::exact_env_on();
    cfg.fast_kernels = !cfg.exact && detail::fast_kernels_env_on();
    const bool F = cfg.fast_kernels;   // default of the six new-kernel switches below

    // Lossless features (active in BOTH EXACT and FAST unless individually turned off via sub-switch=0):
    // Note: nt_mall defaults OFF in EXACT to guarantee 4/4 100% greedy bit-identity with OFF (verified on p620).
    // NT_MALL: decode-only, changes prose tokens and lowers prose decode by 5% with DFlash 2 (p620 only-X matrix): off in both modes now.
    cfg.nt_mall        = detail::parse_env_truthy("STRATA_INK_R9700_NT_MALL", false);
    cfg.spec_opt       = detail::parse_env_truthy("STRATA_INK_R9700_SPEC", true);
    // Single-pass prefill computes the last prompt token inside the big batch instead of alone after the checkpoint; on HIP a row of a batch is not bit-identical to the same row alone,
    // so it changes tokens. Off in EXACT (measured on p620: EXACT with it differs from off on 3 of 4 prompts, without it on 0 of 4); STRATA_INK_R9700_ASYNC_CKPT=1 forces it.
    // With DFlash 2 it also changed code/prose tokens and lowered code decode by 12% (only-X matrix): off in both modes, STRATA_INK_R9700_ASYNC_CKPT=1 still enables it.
    cfg.async_ckpt     = detail::parse_env_truthy("STRATA_INK_R9700_ASYNC_CKPT", false);
    // On-GPU top-128 candidate rows: ON in the fast kernel set (and in EXACT, unchanged). In the 0.2.23 default set the backend decides by the slot count (off at one slot, on at 2 and more, where the batched drafter step needs them):
    // measured on p620, with them the default set decodes 1.6% slower than base 8db8753d5 at one slot (DFlash 2, prompts_many, tokens the same on and off, 36 of 36), and without them it is
    // 9% slower at C64. STRATA_INK_R9700_CAND=1 / 0 written out always wins.
    cfg.cand_rows      = detail::parse_env_truthy("STRATA_INK_R9700_CAND", F || cfg.exact);

    // Lossy features (STRICTLY OFF in EXACT mode, ON by default in FAST mode unless sub-switch=0):
    if (!cfg.exact) {
        // FIXED_SWA keeps swa_ring_ at the window (1024) with no margin: a later row of a small batch (DFlash verify rows, prompt chunks under 64) overwrites a key an earlier row still reads.
        // Measured on p620 (2047 real tokens, KLD vs the one-token path): width 16 = 0.0144 prose / 0.0090 code with it, 0.000000 without; PPL 6.80 against 7.22. Opt-in only now.
        cfg.fixed_swa_ring = detail::parse_env_truthy("STRATA_INK_R9700_FIXED_SWA", false);
        cfg.fp8_trunk      = detail::parse_env_truthy("STRATA_INK_R9700_FP8_TRUNK", true);
        cfg.fp8_moe        = detail::parse_env_truthy("STRATA_INK_R9700_FP8_MOE", true);
        cfg.tree_fp8_moe   = detail::parse_env_truthy("STRATA_INK_R9700_TREE_FP8_MOE", false);
        cfg.fp8_decode     = detail::parse_env_truthy("STRATA_INK_R9700_FP8_DECODE", false);   // measured with DFlash 2: FP8 rows for B <= 16 lower decode (prose -14%, chat -16..-21%, tool -20% for the trunk), so off
        cfg.fused_rel_attn = detail::parse_env_truthy("STRATA_INK_R9700_FUSED_ATTN", true);
        cfg.q8_trunk       = detail::parse_env_truthy("STRATA_INK_R9700_Q8_TRUNK", F);
        cfg.q6_trunk       = detail::parse_env_truthy("STRATA_INK_R9700_Q6_TRUNK", false);
        cfg.q5_trunk       = detail::parse_env_truthy("STRATA_INK_R9700_Q5_TRUNK", false);
        cfg.q5_wo          = detail::parse_env_truthy("STRATA_INK_R9700_Q5_WO", false);
        cfg.w2_1exp        = detail::parse_env_truthy("STRATA_INK_R9700_W2_1EXP", false);
        cfg.mall_pin       = detail::parse_env_truthy("STRATA_INK_R9700_MALL_PIN", false);
        cfg.sf4_trunk      = detail::parse_env_truthy("STRATA_INK_R9700_SF4_TRUNK", false);
        cfg.q4_gvwo        = detail::parse_env_truthy("STRATA_INK_R9700_Q4_GVWO", false);
        cfg.q4_gatea       = detail::parse_env_truthy("STRATA_INK_R9700_Q4_GATEA", false);
        cfg.coda_sf4       = detail::parse_env_truthy("STRATA_INK_R9700_CODA_SF4", F);
        cfg.gqa4_attn      = detail::parse_env_truthy("STRATA_INK_R9700_GQA4", F);
        cfg.kcoal_moe      = detail::parse_env_truthy("STRATA_INK_R9700_KCOAL_MOE", F);
        cfg.q4_screen      = detail::parse_env_truthy("STRATA_INK_R9700_Q4_SCREEN", F);
        cfg.df2_fast       = detail::parse_env_truthy("STRATA_INK_R9700_DF2_FAST", F);
        // On 8-16 GB RDNA4 (RX 9060 / RX 9070 / RX 9070 XT), cap default chunk to 2048 so scratch stays memory-safe
        // (post-load VRAM guard steps further down to 512 if needed); verified 32 GB R9700 keeps 8192 / 16384!
        const int def_chunk = cfg.is_r9700_32g ? (F ? 16384 : 8192) : 2048;
        cfg.prefill_chunk  = detail::parse_env_int("STRATA_INK_R9700_CHUNK", def_chunk);
        if (cfg.prefill_chunk < 512) cfg.prefill_chunk = 512;
        if (cfg.prefill_chunk > 16384) cfg.prefill_chunk = 16384;
        cfg.v2 = F || cfg.q8_trunk || cfg.gqa4_attn || cfg.kcoal_moe || cfg.q4_screen || cfg.df2_fast || cfg.coda_sf4;
    } else {
        // EXACT is the lossless form (tokens equal to STRATA_INK_R9700=0): its prefill chunk is 0 (the baseline 512) and it NEVER uses the fixed SWA ring. FIXED_SWA keeps the ring at the
        // window with no margin, so a later row of a small batch overwrites a key an earlier row still reads (KLD 0.0144 at width 16, measured); a bigger chunk therefore cannot be
        // bought with it in EXACT. STRATA_INK_R9700_EXACT_CHUNK above 512 and STRATA_INK_R9700_FIXED_SWA=1 are ignored here, with one line on stderr.
        cfg.prefill_chunk = detail::env_set("STRATA_INK_R9700_EXACT_CHUNK") ? 512 : 0;
        cfg.fixed_swa_ring = false;
        if (detail::env_set("STRATA_INK_R9700_EXACT_CHUNK") && detail::parse_env_int("STRATA_INK_R9700_EXACT_CHUNK", 512) > 512) {
            std::fprintf(stderr, "[ink-hip] STRATA_INK_R9700_EXACT_CHUNK above 512 ignored: EXACT keeps the baseline chunk (a bigger one needs the fixed SWA ring, which changes tokens)\n");
        }
        if (detail::env_set("STRATA_INK_R9700_FIXED_SWA") && detail::parse_env_truthy("STRATA_INK_R9700_FIXED_SWA", false)) {
            std::fprintf(stderr, "[ink-hip] STRATA_INK_R9700_FIXED_SWA ignored in EXACT mode (it changes tokens)\n");
        }
    }

    cfg.bspec_k = std::max(1, std::min(3, detail::parse_env_int("STRATA_INK_R9700_BSPEC_K", 2)));
    return cfg;
}

}  // namespace strata::inkling2::hip::r9700
