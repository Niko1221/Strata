// ncx_arch.hpp - ARCH FRAME: NVIDIA architecture classes and the per-class tuning table of the ncx runtime.
//
// Why: one set of kernel shapes does not fit every card (Strata keeps separate paths per class for Qwen4 / Inkling-2:
// core/nv_defaults.hpp, core/ink_sm120_table.hpp, inkling2/cuda/ink_rtx5090_cfg.cuh ...). This file is the small frame for
// NemoChonk: detect the class once at load, pick a ArchConfig from the table, let env variables override single fields.
// Rules (same as nv_defaults.hpp): a user override always wins; the table is used only when every visible device is in the
// same class; every entry says which card measured it - an entry with measured == false is a COPY of the PRO 6000 numbers
// waiting for its lane to measure and fill it in (tokens + golden must be checked per class before flipping `measured`).
//
//   BW_BIG    RTX 5090, RTX PRO 6000 (GB202, 170/188 SMs, 96-128 MB L2, 1.8 TB/s)        sm_120   -> measured: PRO 6000
//   BW_SMALL  5080, 5070 Ti, 5070, 5060 Ti, 5050, PRO 4000/5000 (fewer SMs, smaller L2)  sm_120   -> nc-vast
//   ADA       RTX 40 series / L40S / 6000 Ada                                            sm_89    -> nc-vast
//   AMPERE    RTX 30 series / A100 / A6000                                               sm_80/86 -> nc-sm86
//   GB10      DGX Spark (UMA)                                                            sm_121   -> nc-spark
//   TURING / VOLTA / PASCAL                                                              sm_75 / 70 / 60,61 -> nc-vast2
//   HOPPER    H100 / H200                                                                sm_90    (not a target, falls back to the AMPERE-like defaults)
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

namespace ncx {

enum class ArchClass : int { UNKNOWN = 0, BW_BIG, BW_SMALL, ADA, AMPERE, HOPPER, GB10, TURING, VOLTA, PASCAL, PASCAL_SM60, RDNA4, RDNA3, RDNA35, RDNA2 };

inline const char* arch_class_name(ArchClass c) {
    switch (c) {
        case ArchClass::BW_BIG: return "BW-big";
        case ArchClass::BW_SMALL: return "BW-small";
        case ArchClass::ADA: return "Ada";
        case ArchClass::AMPERE: return "Ampere";
        case ArchClass::HOPPER: return "Hopper";
        case ArchClass::GB10: return "GB10";
        case ArchClass::TURING: return "Turing";
        case ArchClass::VOLTA: return "Volta";
        case ArchClass::PASCAL: return "Pascal";
        case ArchClass::PASCAL_SM60: return "Pascal-sm60";
        case ArchClass::RDNA4: return "RDNA4";
        case ArchClass::RDNA3: return "RDNA3";
        case ArchClass::RDNA35: return "RDNA3.5";
        case ArchClass::RDNA2: return "RDNA2";
        default: return "unknown";
    }
}

struct ArchInfo {
    int dev = 0, sm = 0, sm_count = 0;
    size_t l2_bytes = 0, vram_bytes = 0;
    std::string name;
    std::string pci_bus_id;
    std::string uuid;
    bool integrated = false;
    bool is_navi21 = false;
    ArchClass cls = ArchClass::UNKNOWN;
};

// kernel configs, launch shapes, graph policy, expert-pool policy and drafting policy of one class
struct ArchConfig {
    // --- expert kernels (launch shapes) ---
    int w1_rows_per_warp = 4;   // k_expert_w1: rows per warp {1,2,4}
    int w2_passes = 4;          // k_expert_w2: 8-row passes per block {1,2,4}
    bool expert_int8 = false;   // int8 activations + dp4a in the expert kernels (default off until golden-checked on the class)
    // --- graph policy ---
    bool graphs = true;         // capture position-independent layer runs as CUDA graphs
    int graph_max_t = 8;        // largest token count captured
    // --- expert pool (VRAM tier) policy ---
    int scratch_div = 8;        // scratch region = nslots / scratch_div ...
    int scratch_min = 16, scratch_max = 128;  // ... clamped to [min, max] slots
    double reserve_gib = 0.375; // VRAM kept free beyond the plan
    // --- drafting policy ---
    bool drafting_default_on = false;  // DMTP-5 is off by default until it measures faster than plain decode on this class
    // sp-draft: lossless speculative decode of `ncx serve` (verify windows, greedy output identical to plain). Lookup / predicted-output drafts are
    // on wherever the pool covers enough experts; the DMTP-5 chain (spec_mtp) only where its measured window cost pays.
    bool spec_mtp = false;       // serve: draft with the DMTP-5 chain (needs --dmtp5); NCX_SPEC_MTP=0|1
    int spec_max_t = 8;          // largest verify window (rows) of serve; NCX_SPEC_MAXT
    double spec_gate = 1.0;      // MTP is drafted every cycle while its measured rate ratio vs plain is >= this (0 = every cycle); NCX_SPEC_MTPGATE
    bool spec_sampled = false;   // serve: also draft requests with temperature > 0 (lossless Target Direct Sample Match); NCX_SPEC_SAMPLED=0|1
    double spec_gate_sampled = 0.0;  // for temperature > 0: pause MTP while measured speed ratio is below this
    double spec_rho0 = 0.29;     // prior cost of one more window row as a share of a plain step (the policy measures the real one); NCX_SPEC_RHO
    bool spec_cpu_experts = false;  // drafting uses the CPU experts too where the start-up timing finds them faster than the slab copies
    float dcut = 0.35f;
    int mtp_max_depth = 3;       // Fast Partial-MTP chained autoregressive draft depth (1..3); NCX_MTP_DEPTH
    int max_draft_slots = 4;
    // --- expert kernels, int8 dp4a path (ncx_sm86_experts.cuh): activation quantised per 128-block, weights decoded to packed int8 ---
    float cpu_off_link_gbs = 18.f;  // CPU-expert auto policy (nc-vast): off when the measured pinned H2D bandwidth is at least this (GB/s); 0 = no probe
    bool cpu_off_on_fast_link = false;  // true: disable both pinned and pageable CPU experts automatically when pinned H2D >= cpu_off_link_gbs
    double cpu_off_pool_frac = 0;  // > 0: no CPU experts for the misses when the VRAM pool holds at least this share of all experts (user --cpu-experts / NCX_CPU_EXPERTS win)
    bool trunk_dp = false;      // dp4a single-token trunk GEMV with 16-bit activation planes (ncx_sm86_trunk.cuh)
    bool dm_global = true;      // sp-trunk: the dp4a trunk GEMV reads its activation planes from global memory (k_dm_prep + k_gemv_q8dg); false = the shared-memory kernel (NCX_DM_SMEM=1)
    bool expert_f16 = false;    // sm_60 only: FP16 HFMA2 decode experts (ncx_s60_decode.cuh); opt-in, NCX_EXPERT_F16=1
    int expert_i8 = 0;          // 0 float kernels, 1 int8 activations, 2 16-bit activations (two int8 planes)
    // --- misc ---
    int grouped_dp4a = 0;          // CUDA sm_61+, grouped routed-expert prefill with DP4A X8 (1) or X16 (2); Pascal default = 2, NCX_GROUPED_DP4A=0|1|2
    bool pp_dp4a = false;          // CUDA sm_61+, DP4A S8_K trunk prefill GEMM (ncx_pp_trunk_dp4a.cuh); Pascal default = true, NCX_PP_DP4A=0|1
    bool bf16_f32 = false;         // CUDA pre-Volta (sm < 70), reuse d_wscratch for FP32 cuBLAS on BF16 prefill linears; Pascal default = true, NCX_BF16_F32=0|1
    int grouped_i8 = 0;            // sp-pp: INT8 mma.sync m16n8k32 grouped prefill experts (ncx_expert_grouped_i8.inc): 0 = TF32 grouped, 1 = int8 activation plane, 2 = two planes; sm_80+ only
    int pp_x16 = 1;                // sp-pp-trunk: 1 = two int8 planes (X16), 0 = one int8 plane (X8, +6-8% PP, golden-clean on sm_80/86/89/120); NCX_PP_X16 overrides
    bool grouped_f16 = false;      // sp-pp-old: FP16 wmma grouped prefill of the routed experts (ncx_oldtc_experts.cuh), Turing / Volta (no TF32 there); NCX_GROUPED_F16=0|1
    bool gdp_wy = true;            // chunked WY prefill of the gated delta product (hipBLAS strided sgemm + small kernels) for chunks >= 32 tokens; off = the per-token recurrence kernel (NCX_NO_WY=1 / NCX_WY=0|1)
    bool wmma_gemm = false;        // AMD: native Wave32 INT8 WMMA (gfx11/gfx12) or zero-spill fdot2 (gfx103x) trunk GEMM; NCX_WMMA_GEMM overrides
    bool hip_lds_tb = false;       // AMD: LDS-staged TB=8 multi-token decode trunk GEMV (gfx12 win, gfx11 off); NCX_HIP_LDS_TB overrides
    bool direct_pin = false;       // AMD: zero-sync direct-mapped pinned RAM + hipGraph capture when 100% of experts fit in VRAM+pinned RAM; NCX_DIRECT_PIN overrides
    bool grouped_prefill = false;  // tensor-core prefill of the routed experts grouped by expert (ncx_expert_grouped.inc); off until measured on the class
    bool bw_experts = false;       // sp-pp-bw: sm_120 block-scaled MXFP4 MMA (kind::mxf8f6f4) for the MXFP4 experts of the grouped prefill path; NCX_BW=1/0 overrides
    double cpu_on_pool_frac = 0;  // > 0: CPU experts for the misses even below 16 host threads while the pool holds less than this share of the experts (sp-fleet: 2080 Ti +47% decode)
    int default_tmax = 512;     // prefill chunk (tokens) when --tmax is not given
    bool shortcut_overlap = false;  // nc-fastmtp: decode windows run the mixer on a 2nd stream beside the routed experts (ShortcutMoE: they read the pre-mixer residual)
#if defined(STRATA_USE_HIP)
    bool sh_early = false;          // sp-mega: early shared expert behind mixer on 2nd stream (NCX_SH_EARLY overrides)
    bool early_launch = false;      // sp-moe: early resident expert launch before sync (NCX_EARLY overrides)
#else
    bool sh_early = true;
    bool early_launch = true;
#endif
    bool l2_prefetch = false;       // sp-trunk: side-stream next-layer weight warm-up into L2/Infinity Cache (NCX_PF overrides)
    int pf_mode = 3;                // NCX_PF_MODE overrides (2 = next GDP w_in, 3 = shared + next GDP w_in)
    int pf_blocks = 0;              // 0 = auto (max(8, sm_count*11/50)); NCX_PF_BLOCKS overrides
    int hip_q8h_rw = 0;             // AMD RDNA2: single-launch q8h trunk GEMV RW (0=off, 2=RW2 x16 bit-exact; NCX_HIP_Q8H overrides)
    int r2_gemm_i8 = 0;             // AMD RDNA2: 64x64x64 sdot4 trunk prefill GEMM (0=fdot2, 1=sdot4; NCX_R2_GEMM_I8 overrides)
    int r2_sdot4 = 0;               // AMD RDNA2: grouped prefill (0=fdot2, 1=legacy, 2=64x16, 3=64x32, 4=64x64, 5=adaptive; NCX_R2_SDOT4 overrides)
    bool measured = false;      // true only for entries measured on a card of this class
    const char* source = "";    // which card measured the numbers (or what they were copied from)
};

inline ArchClass classify_arch(int sm, int sm_count, bool integrated) {
    if (sm == 121) return ArchClass::GB10;
    if (sm >= 100 && sm < 121) return (sm_count >= 160 ? ArchClass::BW_BIG : ArchClass::BW_SMALL);  // sm_120 reports 120
    if (sm == 120) return sm_count >= 160 ? ArchClass::BW_BIG : ArchClass::BW_SMALL;
    if (sm == 90) return ArchClass::HOPPER;
    if (sm == 89) return ArchClass::ADA;
    if (sm == 86 || sm == 87 || sm == 80) return ArchClass::AMPERE;
    if (sm == 75) return ArchClass::TURING;
    if (sm == 70 || sm == 72) return ArchClass::VOLTA;
    if (sm == 60) return ArchClass::PASCAL_SM60;
    if (sm == 61 || sm == 62) return ArchClass::PASCAL;
    (void)integrated;
    return ArchClass::UNKNOWN;
}

inline bool detect_arch(int dev, ArchInfo& a) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    a.dev = dev;
    a.sm = p.major * 10 + p.minor;
    a.sm_count = p.multiProcessorCount;
    a.l2_bytes = (size_t)p.l2CacheSize;
    a.vram_bytes = p.totalGlobalMem;
    a.name = p.name;
    a.integrated = p.integrated != 0;
    {
        char bdf[32];
        std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
        a.pci_bus_id = bdf;
    }
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && (CUDART_VERSION >= 10000)
    {
        const unsigned char* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
        char ub[64];
        std::snprintf(ub, sizeof(ub), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                      u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                      u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        a.uuid = ub;
    }
#elif defined(STRATA_USE_HIP) && defined(HIP_VERSION_MAJOR) && (HIP_VERSION_MAJOR >= 5)
    {
        hipUUID hu{};
        if (hipDeviceGetUuid(&hu, dev) == hipSuccess) {
            const unsigned char* u = reinterpret_cast<const unsigned char*>(hu.bytes);
            char ub[64];
            std::snprintf(ub, sizeof(ub), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                          u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                          u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
            a.uuid = ub;
        }
    }
#endif
    a.cls = classify_arch(a.sm, a.sm_count, a.integrated);
#if defined(STRATA_USE_HIP)
    // AMD: HIP reports gfx1201 as compute capability 12.0 and gfx1100 as 11.0, which the NVIDIA classes above would claim: classify by the gfx name
    {
        const std::string g = p.gcnArchName;  // "gfx1201:sramecc-:xnack-"
        if (g.rfind("gfx1201", 0) == 0 || g.rfind("gfx1200", 0) == 0) a.cls = ArchClass::RDNA4;
        else if (g.rfind("gfx1151", 0) == 0 || g.rfind("gfx1150", 0) == 0) a.cls = ArchClass::RDNA35;
        else if (g.rfind("gfx110", 0) == 0) a.cls = ArchClass::RDNA3;
        else if (g.rfind("gfx103", 0) == 0) { a.cls = ArchClass::RDNA2; a.is_navi21 = (g.rfind("gfx1030", 0) == 0); }
        else a.cls = ArchClass::UNKNOWN;
        a.name += std::string(" (") + g.substr(0, g.find(':')) + ")";
    }
#endif
    if (const char* f = std::getenv("NCX_ARCH_CLASS")) {  // force a class (testing a table entry on another card)
        const struct { const char* n; ArchClass c; } m[] = {{"bw-big", ArchClass::BW_BIG}, {"bw-small", ArchClass::BW_SMALL}, {"ada", ArchClass::ADA},
                                                            {"ampere", ArchClass::AMPERE}, {"hopper", ArchClass::HOPPER}, {"gb10", ArchClass::GB10},
                                                            {"turing", ArchClass::TURING}, {"volta", ArchClass::VOLTA}, {"pascal", ArchClass::PASCAL},
                                                            {"pascal-sm60", ArchClass::PASCAL_SM60},
                                                            {"rdna4", ArchClass::RDNA4}, {"rdna3", ArchClass::RDNA3}, {"rdna35", ArchClass::RDNA35}, {"rdna2", ArchClass::RDNA2}};
        for (auto& e : m) if (std::strcmp(f, e.n) == 0) a.cls = e.c;
    }
    return true;
}

// The table. Fill in a class by measuring on that card (ncx kbench / bench / golden), then set measured = true.
inline ArchConfig arch_table(ArchClass c) {
    ArchConfig k;  // defaults = what the PRO 6000 measured
    switch (c) {
        case ArchClass::BW_BIG:
            k.l2_prefetch = true;
            k.measured = true;
            k.shortcut_overlap = true;  // nc-fastmtp 12-18: measured on an RTX 5090 (Compact, pool mode)
            k.grouped_prefill = true;   // sp-trunk 12-19: TF32 tensor-core grouped experts for prefill (nc/spark ef143e83de): PRO 6000 Compact 4096 prefill 783 -> 2403 tok/s
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.bw_experts = true;        // M2: fused relu2+MXFP8 epilogue, BT4=96 (2 CTAs/SM), 1D grid (5090 32K 6505 tok/s, 128K 4832 tok/s; NCX_BW=0 disables)
            k.pp_x16 = 0;               // M2: 1-plane X8 trunk GEMM with kGrpM=8 swizzle + 0x4B400000 zero-I2F (+6-8% PP, gen8 6/8 bit-exact)
            k.source = "RTX PRO 6000 Blackwell (188 SMs, 128 MB L2) 12-18: kbench + bench";
            // sp-moe 12-19: the dp4a expert path (ncx_sm86_experts.cuh, 16-bit activation planes) was Ampere-only; on the PRO 6000 it is 2x faster than the float
            // kernels per layer call (kbench T=1 mixed 70 -> 25.5 us, T=5 173 -> 64 us) and moves pool-mode decode (30 GiB cap, ~5090) 137 -> 172 tok/s, prefill 601 -> 1269.
            k.trunk_dp = true;  // sp-trunk 12-19: dp4a trunk GEMV (ncx_sm86_trunk.cuh) on BW-big: Compact decode 194 -> 200.8, Ultra 176.9 -> 210.8 tok/s (PRO 6000); decode-path golden (--tmax 1) Compact top-1 0.9305 KL 0.0673 vs 0.9291 / 0.0674 without
            k.default_tmax = 1024;  // sp-pp 12-19: kept at 1024: 5090 box (pool mode) prefill 4K / 32K tmax 1024 4833 / 6104 vs 4096 4329 / 6489, but decode 221.8 vs 202.2 (a bigger row scratch takes pool slots). PRO 6000 (full residency) can take 4096: not measured here. sp-trunk: PRO 6000 Compact prefill 4096: tmax 512 2454, 1024 2921, 2048 3196, 4096 3334 tok/s (decode unchanged in full mode); 5090 pool mode 1024 is the compromise (scratch grows with tmax and takes pool slots: 2048 cost 1.2 GiB of experts, decode -4..-8%)
            k.expert_i8 = 1;  // sp-moe 12-19: int8 activations (one dp4a plane) instead of 16-bit: golden unchanged (PRO 6000 36 prompts: Compact 0.9297 / KL 0.0675, Ultra 0.9730 / 0.0117 vs 0.9299 / 0.0675, 0.9736 / 0.0117), identity kept; 3090 +2.5% decode (87.7 vs 85.6), drafted +3%
            // sp-draft 12-19 (lossless drafting, greedy output identical to plain in every run): with the dp4a experts a verify row costs 0.12 of a step on the
            // 5090 / PRO 6000 (T2 6.3 ms vs T1 5.6), so ONE DMTP-5 draft per cycle pays: serve drafts it every cycle (gate 0) and does not run the 4-slot second
            // pass (dcut > 1: it costs 0.6 ms and its extra drafts are almost never accepted). Compact chat prompts, spec2 plain -> drafting: PRO 6000 181 -> 231,
            // 5090 152-174 -> 231, 5090 Ultra 135 -> 185 tok/s (tau 1.6); the default policy (rate-ratio gate, dcut 0.22) gave 196 / 195 / 161.
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.spec_sampled = true;
            k.spec_gate_sampled = 0.0;
            k.spec_rho0 = 0.16;
            k.dcut = 0.20f;
            k.mtp_max_depth = 6;
            k.cpu_off_on_fast_link = true;
            // GSQ-RCO GGUF (2.75.gguf): PRO 6000 96G (100% R4, W2P=4) PP4096 5624.3 / dec 240.37 tok/s (vs raw IQ 3805.7 / 197.88);
            // RTX 5090 32G (raw IQ, W2P=2) PP4096 3640.2 / plain 230.6 / DMTP-5 289.0 tok/s (code 340.6, 4/4 bit-exact, Golden-36 0.9202 / KL 0.0603).
            k.source = "RTX PRO 6000 / RTX 5090 Blackwell: dp4a experts + Full/Adaptive MTP (all-512 on >=22 GiB, 32K 2b proxy, dual-stream CUDA graph, depth 1-6)";
            break;
        case ArchClass::BW_SMALL:
            // RTX 5080 / 5070 Ti / 5070 / 5060 Ti (Vast, nc-vast 12-18), Compact, bench 4096 prefill + 128 decode. Pool mode (16 GiB cards hold ~30% of the
            // experts), so time goes to expert copies/misses, not to launch shapes: W1R/W2P/scratch/reserve sweeps moved < 5% (noise) and stay at the defaults.
            // 5080: tmax 512/1024/2048/4096 = prefill 316/380/427/458 tok/s but decode 67/66/65/59 (a bigger chunk takes pool slots) -> 1024.
            // NCX_PIN_FRAC experiment (LRU never evicts the top-prior slots) lowered the hit rate (5080 0.829 -> 0.677 at 90%): not kept.
            k.measured = true;
            k.shortcut_overlap = true;  // A/B measured on RTX 5080 (BW-small): 120.6 -> 126.7 tok/s (+5.1%); runs mixer+shared on st2 beside routed experts + copies on st/stc
            k.default_tmax = 2048;  // sp-fleet 07:36 chunk sweep (5080 / 5060 Ti: prefill 32K +15%, decode -2%); cards of <= 12 GiB keep 1024 (arch_vram_rules)
            k.expert_i8 = 1;  // sp-moe 12-19: dp4a experts as BW-big (same sm_120 ISA; golden per class below)
            k.grouped_prefill = true;  // sp-moe 12-19, see BW-big
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.bw_experts = true;       // M2: fused relu2+MXFP8 epilogue, BT4=96 (2 CTAs/SM), 1D grid (sm_120a)
            k.pp_x16 = 0;              // M2: 1-plane X8 trunk GEMM with kGrpM=8 swizzle + zero-I2F
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 0.25f;
            k.mtp_max_depth = 4;
            k.cpu_off_on_fast_link = true;
            // GSQ-RCO GGUF (2.75.gguf): PRO 5000 72G (100% R4, W2P=4) PP4096 4791.1 / dec 216.72 (vs raw IQ 3820.0 / 196.60);
            // RTX 5060 Ti 16G (pool 5887 slots, 76.8% hit, AVX2 CPU misses) PP4096 1390.3 / dec 65.19 tok/s (0 SSD reads).
            k.source = "RTX 5080/5070 Ti/5070/5060 Ti (Vast, nc-vast 12-18): pool mode is copy/miss bound; prefill chunk 1024; CPU experts only on slow host links; dp4a experts + adaptive MTP";
            break;
        case ArchClass::ADA:
            // RTX 4090 / 4070 Ti (Vast, nc-vast 12-18): same picture; 4090 tmax 512/1024/2048 prefill 577/575/684 decode 86/81/85, 4070 Ti 228/325/361 and 30.4/29.7/27.4 -> 1024
            k.measured = true;
            k.default_tmax = 2048;  // sp-fleet 07:36 chunk sweep (4060 Ti prefill +25%, decode 0%); >= 24 GiB: 4096 (4090 prefill 1846 -> 2314 / 2557 at decode -0.4 / -1.8%), <= 12 GiB: 1024 (arch_vram_rules)
            k.expert_i8 = 1;  // sp-moe 12-19: dp4a experts as Ampere / BW-big
            k.grouped_prefill = true;  // sp-moe 12-19, see BW-big
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.pp_x16 = 0;      // M2: 1-plane X8 trunk GEMM (4090 32K 5678 -> 6032 tok/s, gen8 6/8 bit-exact)
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.cpu_off_pool_frac = 0.35;  // 4090 (24 GiB): the pool holds 40% of the Compact experts and the copy path wins (93 vs 63 tok/s with CPU experts); its host-link probe varies 10-23 GB/s with the load of the shared host
            k.cpu_off_on_fast_link = true;
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 0.22f;
            k.mtp_max_depth = 5;
            // GSQ-RCO GGUF (2.75.gguf): RTX 4090 24G (pool 9578 slots, 90.5% hit, W2P=2, copy path beats 16t AVX2 90.58 vs 77.22) PP4096 2672.9 / dec 90.58 tok/s.
            k.source = "RTX 4090/4070 Ti (Ada): dp4a experts + Adaptive MTP (all-512 on >=22 GiB, 32K 2b proxy, dual-stream CUDA graph, depth 1-5)";
            break;
        case ArchClass::AMPERE:
            // RTX 3090 (Vast, EPYC 7B12, PCIe4 x16), Compact + Ultra, 12-18: kbench layer-call 103-144 us -> 53-58 us with the dp4a expert path (16-bit activations,
            // golden unchanged); the launch shapes only matter for the float path (kept at the measured best 2 / 2); default_tmax is re-measured below.
            k.measured = true;
            k.source = "RTX 3090 sm_86 (82 SMs, 6 MiB L2, PCIe4 x16) nc-sm86 12-18";
            k.expert_i8 = 1;
            k.grouped_prefill = true;  // sp-moe 12-19: 3090 4096-token prefill 745 -> 1192 (tmax 1024), 1469 (tmax 4096); PCIe bound after that
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.pp_x16 = 0;      // M2: Ampere 64x128x64 2-stage X8 trunk GEMM with kGrpM=8 swizzle + zero-I2F
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.cpu_off_pool_frac = 0.35;  // 3090 Compact: pool 40% of the experts, copy path 90.7 tok/s vs CPU experts 83.7-85.5
            k.cpu_off_on_fast_link = true;
            k.w1_rows_per_warp = 2;
            k.w2_passes = 2;
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 0.25f;
            k.mtp_max_depth = 4;
            k.default_tmax = 2048;  // sp-moe 12-19 with the grouped pool prefill (3090, 4096-token prefill / decode): tmax 1024 1192 / 91.2, 2048 1348 / 90.7, 4096 1469 / 89.5. Before: 3090 Compact prefill 4096: tmax 128 272, 256 369, 512 480, 1024 593, 2048 680 tok/s (decode 90.5 / 90.2 / 89.8 / 89.5 / 88.8)
            // GSQ-RCO GGUF (2.75.gguf): RTX 3090 24G (pool 10023 slots, 90.9% hit, copy path beats 16t AVX2 75.33 vs 69.11) PP4096 1759.5 / dec 75.33;
            // RTX 3060 12G (pool 3888 slots, 73.7% hit, 16t AVX2 CPU misses, W2P=2) PP4096 841.0 / dec 37.35 tok/s.
            break;
        case ArchClass::GB10:  // DGX Spark, measured by nc-spark on a Vast GB10 (12-18); decode shapes: see the sweep in phaseA-tests/notes-nc-spark.md
            k.measured = true;
            k.w1_rows_per_warp = 2;    // decode sweep (Compact, 192 tokens): 34.7-35.3 tok/s for every shape, 2 x 2 best; LPDDR5X-bound, shapes hardly matter
            k.w2_passes = 2;
            k.grouped_prefill = true;  // TF32 tensor-core experts for prefill: 181 -> 884 tok/s (Compact, tmax 1024), golden unchanged
            k.default_tmax = 1024;     // 740 tok/s at 512, 884 at 1024
            // expert_int8 stays off: +4% decode (36.6 tok/s) but the greedy tokens change (4 prompts x 96 tokens differ), not golden-checked
            // graphs stay on: 35.1 vs 33.7 tok/s without
            k.spec_mtp = true;         // P03: enable Fast Partial-MTP & sampled drafting on GB10 UMA
            k.spec_gate = 0.0;
            k.spec_sampled = true;
            k.spec_gate_sampled = 0.0;
            k.dcut = 0.25f;
            k.mtp_max_depth = 4;
            k.drafting_default_on = false;  // DMTP-5 measured x1.0 to x1.06 here (cycle cost about 2 plain steps)
            k.source = "DGX Spark GB10 (48 SMs, UMA, 273 GB/s) 12-18: bench / longctx / golden (nc-spark)";
            break;
        // Measured by nc-vast2 on Vast rentals 12-18 (Compact pack, pool mode, bench prefill 2048 / decode 128, 2 repeats; golden = 10 teacher prompts, 1403 positions).
        // Expert-kernel shapes (W1R/W2P), graphs (pool mode never captures), scratch policy move decode by <= 3% on these cards: decode is bound by PCIe expert
        // fetches and the int8 trunk. What does move: the prefill chunk (tmax) and the int8-activation dp4a expert kernels. Golden with int8 experts:
        // top-1 91.9-92.0% / KL 0.085-0.086, same as without (91.95% / 0.0859).
        case ArchClass::TURING:
            k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.trunk_dp = true;  // Issue #10484: dp4a 16-bit-plane single-token trunk GEMV on sm_75
            k.grouped_f16 = false; k.grouped_prefill = true; k.grouped_i8 = 1;  // sm_75 INT8 mma (4x m8n8k16) grouped prefill experts
            k.expert_i8 = 2;  // sp-fleet 05:15 (2080 Ti):16-bit-activation dp4a experts decode +6%, prefill +24%, golden 92.30 / 0.0846
            k.cpu_on_pool_frac = 0.40;  // sp-fleet 05:15: CPU experts (8 threads) decode +47% on a 12-thread host when the pool holds < 40% of the experts
            // GSQ-RCO GGUF (2.75.gguf): RTX 2080 Ti 11G (pool 3300 slots, 70.0% hit, 6t AVX-512 CPU misses, W2P=2, FP16 TC trunk + grouped dp4a PP) PP4096 493.1 / dec 66.00 tok/s.
            k.source = "RTX 2080 Ti 11 GB (Vast, PCIe 3.0) 12-18: tmax 1024 prefill +26% (decode -4%), int8 experts prefill +14% decode +4%; W1R/W2P/scratch flat; DMTP-5 x0.68 so off";
            break;
        case ArchClass::VOLTA:
            k.w1_rows_per_warp = 2; k.w2_passes = 2; k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.grouped_f16 = true;  // sp-pp-old 12-19: FP16 wmma grouped experts + FP16 cuBLAS trunk for prefill
            k.trunk_dp = true;     // dp4a single-token trunk GEMV (sm_70 has native __dp4a)
            k.expert_i8 = 2;       // sp-fleet 05:15 (V100): decode +14%, prefill +54%, golden 92.09 / 0.0839
            k.cpu_on_pool_frac = 0.40;
            k.cpu_off_pool_frac = 0.35;  // 32 GB V100 Compact: turning off CPU experts at >= 35% VRAM pool coverage jumps 109.3 -> 125.1 tok/s (+15%, 5/5 bit-identical)
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 0.35f;
            // GSQ-RCO GGUF (2.75.gguf): Tesla V100-PCIE-32GB (pool 13761 slots, 99.3% hit, W2P=2, FP16 TC trunk + grouped dp4a PP) PP4096 813.3 / dec 82.25 tok/s.
            k.source = "Tesla V100-SXM2 16 GB (sm_70): FP16 TC trunk (S8_K + S4_K/S3_K) & grouped experts, trunk_dp, Fast Partial-MTP, borrowed PP 4096";
            break;
        case ArchClass::PASCAL:
            k.w1_rows_per_warp = 2; k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.trunk_dp = true;     // dp4a single-token trunk GEMV (sm_61 has native __dp4a; TITAN Xp decode +16%)
            k.expert_i8 = 2;       // 16-bit-activation dp4a decode experts (combined with trunk_dp: +34% decode on TITAN Xp)
            k.pp_dp4a = true;
            k.grouped_dp4a = 2;
            k.bf16_f32 = true;
            k.source = "Tesla P40 24 GB / GTX 1080 Ti / TITAN Xp (sm_61): Pascal DP4A prefill+decode stack (trunk_dp + expert_i8=2 + pp_dp4a + grouped_dp4a X16 + bf16_f32)";
            break;
        case ArchClass::PASCAL_SM60:
            // Tesla P100 (sm_60): GP100 has no hardware __dp4a instruction; keep all DP4A paths off and use FP32/FP16 FMA paths (#10716, #10523).
            k.w1_rows_per_warp = 2; k.default_tmax = 1024;
            k.expert_int8 = false; k.expert_i8 = 0; k.trunk_dp = false;
            k.pp_dp4a = false; k.grouped_dp4a = 0;
            k.bf16_f32 = true;
            k.measured = true;
            k.source = "Tesla P100 (sm_60, no DP4A): FP32 cuBLAS prefill + float expert path, W1R=2";
            break;
        // AMD (nc-hip / ncx/hip-multiarch): strictly separated per-generation entries backed by same-generation hardware A/B.
        case ArchClass::RDNA4:
            k.gdp_wy = false;          // per-token recurrence beats hipBLAS WY on gfx12
            k.trunk_dp = true;
            k.expert_i8 = 1;           // R9700 A/B: 1-plane int8 dp4a beats 2-plane (spec2 104.4 vs 101.4, golden 96.47% vs ref)
            k.wmma_gemm = true;        // native Wave32 INT8 WMMA 128x128x64 (kLdsStride=72, kGrpM=8, s_setprio) for S8_K & S4_K
            k.grouped_prefill = true;
            k.grouped_i8 = 1;          // native Wave32 INT8 WMMA grouped prefill (Compact 4K PP 343 -> 1323 tok/s, Ultra 430 -> 956 tok/s)
            k.hip_lds_tb = true;       // R9700 A/B: LDS-staged TB=8 multi-token decode wins on gfx12 (spec2 101.4 vs 99.5, T4 19.38 vs 20.15 ms)
            k.default_tmax = 1024;     // R9700 32 GB: tmax 1024 + borrowed pp-pool 4096 reclaims ~1.8 GiB VRAM for hot experts while keeping 4096-tok prefill
            k.spec_mtp = true;         // Fast Partial-MTP (Hot-64, 2b proxy, depth 1-3): Compact 70.7 -> 104.4, Ultra 54.0 -> 79.5 (4/4 identical)
            k.spec_gate = 0.0;
            k.dcut = 0.35f;
            k.mtp_max_depth = 3;
            k.cpu_off_on_fast_link = true;  // R9700 36 GB/s PCIe: disable both pinned & pageable CPU experts (+22-26% IQ3_S plain decode + bit-exact parity)
            k.shortcut_overlap = false; // R9700 A/B: overlap regressed 72.5 -> 61.1 tok/s vs defer_pool
            k.direct_pin = false;       // R9700 A/B: LRU pool beats static direct-pin (Compact 75.4/104.9 vs 71.1/68.7, Ultra 65.9/86.2 vs 49.3/39.0)
            k.measured = true;
            k.source = "Radeon AI PRO R9700 gfx1201 (theompc, Win): INT8 WMMA GEMM+bucketed grouped, i8 dp4a, LDS TB=8, tmax 1024+pp4096, Fast Partial-MTP";
            break;
        case ArchClass::RDNA3:
            k.gdp_wy = false;
            k.spec_cpu_experts = true;
            k.trunk_dp = true;
            k.expert_i8 = 1;           // RX 7900 XT A/B: 1-plane int8 dp4a beats 2-plane (789.5/61.6 vs 778.9/61.2, golden 97.02% vs ref)
            k.wmma_gemm = true;        // native Wave32 INT8 WMMA 128x128x64 (kLdsStride=80, kGrpM=8) for S8_K & S4_K
            k.grouped_prefill = true;
            k.grouped_i8 = 1;          // native Wave32 INT8 WMMA bucketed grouped prefill (Compact 4K PP 577 -> 1042 tok/s w/ PP chunk 4096)
            k.hip_lds_tb = false;      // gfx11 A/B: non-LDS path faster than LDS TB=8 on RDNA3
            k.default_tmax = 1024;     // RX 7900 XT 20 GB A/B: tmax 1024 + borrowed PP chunk 4096 -> 1042 PP & 63.4 decode
            k.spec_mtp = true;         // Fast Partial-MTP w/ hipGraph: Compact 49.1 -> 63.3 tok/s (x1.29, 4/4 identical, draft -17%)
            k.spec_gate = 0.0;
            k.dcut = 0.35f;
            k.mtp_max_depth = 3;
            k.shortcut_overlap = false; // RX 7900 XT A/B: overlap regressed 61.2 -> 56.8 tok/s
            k.direct_pin = false;       // RX 7900 XT A/B: 20 GB holds 40% hot slots -> LRU pool beats direct-pin (63.4 vs 26.6 tok/s)
            k.measured = true;
            k.source = "RX 7900 XT gfx1100 (boxia, Linux): INT8 WMMA GEMM+bucketed grouped, i8 dp4a, PP chunk 4096, Fast Partial-MTP";
            break;
        case ArchClass::RDNA35:
            k.gdp_wy = false;
            k.spec_cpu_experts = true;
            k.trunk_dp = true;
            k.expert_i8 = 1;           // Strix Halo A/B: 1-plane int8 dp4a wins (spec2 43.2 vs 41.4, golden 96.72% vs ref)
            k.wmma_gemm = true;        // native Wave32 INT8 WMMA trunk GEMM (Ultra 4K PP 494 -> 1079 tok/s)
            k.grouped_prefill = true;
            k.grouped_i8 = 1;          // native Wave32 INT8 WMMA bucketed grouped prefill (Compact 4K PP 561 -> 917 tok/s)
            k.hip_lds_tb = false;      // Strix Halo A/B: LDS TB=8 regressed 43.2 -> 41.4 tok/s (T2 35.1 vs 33.0 ms)
            k.default_tmax = 4096;     // Strix Halo UMA FULL mode: tmax 4096 maximizes prefill with zero pool penalty
            k.spec_mtp = true;         // Fast Partial-MTP + dedup verify: Compact 33.9 -> 43.1, Ultra 31.7 -> 43.2 tok/s (4/4 identical)
            k.spec_gate = 0.0;
            k.spec_sampled = true;     // Strix Halo A/B: +23-62% IQ3_S / +15-53% IQ2_XXS at T=1.0, 100% bit-exact (NCX_SPEC_SAMPLED=0 disables)
            k.dcut = 0.35f;
            k.mtp_max_depth = 3;
            k.shortcut_overlap = false; // Strix Halo A/B: overlap regressed 33.5 -> 29.4 tok/s
            k.direct_pin = false;       // UMA FULL mode: 100% resident
            k.measured = true;
            k.source = "Radeon 8060S Strix Halo gfx1151 (strix, Win UMA): INT8 WMMA GEMM+bucketed grouped, dedup i8 dp4a, tmax 4096, Fast Partial-MTP";
            break;
        case ArchClass::RDNA2:
            k.gdp_wy = false;
            k.spec_cpu_experts = true;
            // gfx1030/1031/1032: no WMMA and no sudot4; uses v_dot4_i32_i8 (sdot4) + zero-spill v_dot2_f32_f16 (fdot2) GEMM & grouped prefill.
            k.trunk_dp = true;
            k.expert_i8 = 2;           // RX 6700 XT A/B: 2-plane sdot4 beats 1-plane (20.73 vs 20.25 tok/s, golden 97.28% vs ref)
            k.wmma_gemm = true;        // selects zero-spill RDNA2 fdot2 64x64x32 double-buffered LDS GEMM (sdot4 opt-in via NCX_R2_GEMM_I8=1)
            k.grouped_prefill = true;  // selects zero-spill RDNA2 fdot2 64x16 grouped prefill (sdot4 adaptive opt-in via NCX_R2_SDOT4=5)
            k.grouped_i8 = 0;          // RDNA2 has no INT8 WMMA
            k.hip_lds_tb = false;
            k.default_tmax = 1024;     // RDNA2 12 GB A/B: tmax 1024 + borrowed pp-pool 4096 -> 318 PP / 22.3 decode (+55% PP vs tmax 2048)
            k.cpu_on_pool_frac = 0.40; // RDNA2 12 GB pool (<40% experts): CPU misses lift decode 12.8 -> 22.3 tok/s (+75%)
            k.shortcut_overlap = false;
            k.direct_pin = false;
            k.measured = true;
            k.source = "RX 6700 XT gfx1031 (boxia, Linux): RDNA2 zero-spill fdot2 GEMM+grouped, sdot4 experts, tmax 1024+pp4096, cpu_on_pool_frac=0.40";
            break;
        case ArchClass::HOPPER: k.expert_i8 = 2; k.source = "COPY of BW-big (PRO 6000), not measured (no Hopper lane); dp4a experts"; break;
        default: k.source = "unknown class: PRO 6000 defaults"; break;
    }
    return k;
}

// sp-fleet 07:36 prefill-chunk & per-VRAM policy rules (a bigger chunk / overlap / drafter takes pool slots: small cards protect decode)
inline void arch_vram_rules(ArchConfig& k, const ArchInfo& a, double vram_cap_gib = 0.0) {
    double gib = (double)a.vram_bytes / 1073741824.0;
    if (vram_cap_gib > 0.0 && vram_cap_gib < gib) gib = vram_cap_gib;
    switch (a.cls) {
        case ArchClass::BW_SMALL:
            if (gib <= 12.5) k.default_tmax = 1024;
            if (gib >= 22.0) { k.spec_sampled = true; k.spec_gate_sampled = 0.0; }
            else if (gib >= 11.0) { k.spec_sampled = true; k.spec_gate_sampled = 1.0; }
            break;
        case ArchClass::ADA:
            if (gib >= 22.0) { k.default_tmax = 4096; k.spec_sampled = true; k.spec_gate_sampled = 0.0; }
            else if (gib >= 11.0) { k.spec_sampled = true; k.spec_gate_sampled = 1.0; }
            if (gib <= 12.5) k.default_tmax = 1024;
            if (gib >= 15.5) k.shortcut_overlap = true;  // P10: +8.7% to +17.2% on 4090; keep OFF on <=12 GB / 8 GB (4060 regressed -3.2% to -4.2%)
            break;
        case ArchClass::AMPERE:
            if (gib <= 8.5) k.default_tmax = 512;
            if (gib >= 22.0) { k.spec_sampled = true; k.spec_gate_sampled = 0.0; }
            else if (gib >= 11.0) { k.spec_sampled = true; k.spec_gate_sampled = 1.0; }
            if (gib >= 15.5) k.shortcut_overlap = true;  // P10: +8.7% to +16.0% on 3090; keep OFF on <=12 GB / 8 GB
            break;
        case ArchClass::PASCAL: if (a.sm < 61) { k.trunk_dp = false; k.expert_i8 = 0; } break;  // sm_60 (P100) has no hardware __dp4a
        case ArchClass::RDNA4:
            // #11641: RX 9060 XT (16 GB gfx1201) runs in POOL mode (<50% experts resident): tighten scratch_max to 64
            // (saves ~156 MiB / +78 hot slots) and keep cpu_off_on_fast_link=true (native gfx1201 A/B: 82.6 vs 48.7 tok/s
            // on fast PCIe; slow <18 GB/s links still calibrate CPU experts automatically).
            // #11278: Windows WDDM discrete <=16 GB AMD GPUs need ~0.85 GiB DWM/compositor reserve to prevent shared-RAM thrash.
            if (gib <= 16.5) {
                k.default_tmax = 1024;
                k.scratch_max = 64;
#if defined(STRATA_USE_HIP) && defined(_WIN32)
                if (!a.integrated && k.reserve_gib < 0.85) k.reserve_gib = 0.85;
#endif
            }
            // #11712: enable sampled speculative drafting on RDNA4 >= 11 GiB (16 GB RX 9070/9070 XT/9060 XT & 32 GB R9700);
            // real-silicon A/B on 15.8 GiB RDNA4 proved spec_gate_sampled=0.0 (+13.1%..+15.1%, 100% bit-identical) beats 1.0 (+2.2%..+2.6%).
            if (gib >= 11.0) { k.spec_sampled = true; k.spec_gate_sampled = 0.0; }
            break;
        case ArchClass::RDNA3:
            if (gib <= 12.5) k.default_tmax = 1024;
            // #11712: enable sampled speculative drafting on RDNA3 >= 11 GiB (RX 7700/7800/7900 XT/XTX & W7800; +18% to +32% T>0 decode).
            if (gib >= 11.0) { k.spec_sampled = true; k.spec_gate_sampled = 0.0; }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
            // #12882: Windows WDDM on discrete <=16 GB RDNA3 (e.g. RX 7800 XT 16 GB) with sampled DMTP-5,
            // dynamic HIP KV, and GPU vision overflows DXGI budget at 0.85 GiB and trips async launch failures (719).
            if (!a.integrated && gib <= 16.5) {
                const double win_r3_res = (gib >= 14.5) ? 1.75 : (gib >= 11.0 ? 1.25 : 0.85);
                if (k.reserve_gib < win_r3_res) k.reserve_gib = win_r3_res;
            }
#endif
            break;
        case ArchClass::RDNA2:
            if (gib <= 8.5) k.default_tmax = 1024;
#if !defined(_WIN32)
            if (a.is_navi21 && gib >= 14.5) {
                // RX 6800 XT 16 GB (gfx1030, Navi 21, 72 CUs, 128 MB Infinity Cache, Linux ROCm 7.14.1):
                // sdot4 64x64x64 GEMM + adaptive 16/32/64 grouped prefill (+92-106% live prefill) and
                // q8h RW=4 + overlap + sh_early (+5-15% decode, bit-exact).
                // Keep early_launch and l2_prefetch OFF on RDNA2: pipelining hipEventDisableTiming + hipEventSynchronize
                // with concurrent stc/stp hipStreamNonBlocking queues triggers intermittent RDNA2 AQL/SDMA hangs under
                // sustained multi-turn serve (~1/10K-1/20K tokens, same hipEventDisableTiming class as #12888); both OFF
                // passed 25/25 long core_v6 prompts (~120K decode tokens) with zero hangs.
                k.r2_gemm_i8 = 1;
                k.r2_sdot4 = 5;
                k.hip_q8h_rw = 4;
                k.shortcut_overlap = true;
                k.sh_early = true;
                k.early_launch = false;
                k.l2_prefetch = false;
                k.measured = true;
                k.source = "RX 6800 XT gfx1030 (Linux, Navi 21 16 GB / 128 MB IC): RDNA2 zero-spill sdot4 GEMM+adaptive grouped, q8h RW=4, overlap+sh_early";
            }
#endif
#if defined(STRATA_USE_HIP) && defined(_WIN32)
            // #12671: Windows WDDM on discrete 16 GB RDNA2 (RX 6800/6800 XT/6900 XT/6950 XT, gfx1030)
            // commits ~2.38 GiB post-pool WDDM/GART overhead across 256 MiB pinned arenas + H2D seeding;
            // 0.85 GiB overflows DXGI budget and trips H2D seeding ULF at ncx_main.cu:5995.
            // 8 GB cards remain capped in setup_experts() (#10739); 12 GB needs 1.50 GiB; 16 GB needs 2.75 GiB.
            if (!a.integrated && gib <= 16.5) {
                const double win_r2_res = (gib >= 14.5) ? 2.75 : (gib >= 11.0 ? 1.50 : 0.85);
                if (k.reserve_gib < win_r2_res) k.reserve_gib = win_r2_res;
            }
#endif
            break;
        default: break;
    }
}

inline int env_int(const char* n, int dflt) {
    const char* v = std::getenv(n);
    return v ? std::atoi(v) : dflt;
}

// env overrides (a user setting always wins over the table)
inline void arch_apply_env(ArchConfig& k) {
    k.w1_rows_per_warp = env_int("NCX_W1R", k.w1_rows_per_warp);
    k.w2_passes = env_int("NCX_W2P", k.w2_passes);
    if (std::getenv("NCX_NO_GRAPH")) k.graphs = false;
    k.graph_max_t = env_int("NCX_GRAPH_MAX_T", k.graph_max_t);
    k.scratch_div = env_int("NCX_SCRATCH_DIV", k.scratch_div);
    k.scratch_max = env_int("NCX_SCRATCH_MAX", k.scratch_max);
    if (const char* v = std::getenv("NCX_RESERVE_GIB")) k.reserve_gib = std::atof(v);
    if (const char* v = std::getenv("NCX_DRAFT")) k.drafting_default_on = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_OVERLAP")) k.shortcut_overlap = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_SH_EARLY")) k.sh_early = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_EARLY")) k.early_launch = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_PF")) k.l2_prefetch = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_PF_MODE")) k.pf_mode = std::atoi(v);
    if (const char* v = std::getenv("NCX_PF_BLOCKS")) k.pf_blocks = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NCX_HIP_Q8H")) k.hip_q8h_rw = std::atoi(v);
    if (const char* v = std::getenv("NCX_R2_GEMM_I8")) k.r2_gemm_i8 = std::atoi(v);
    if (const char* v = std::getenv("NCX_R2_SDOT4")) k.r2_sdot4 = std::atoi(v);
    if (const char* v = std::getenv("NCX_DCUT")) k.dcut = (float)std::atof(v);
    k.mtp_max_depth = std::max(1, std::min(7, env_int("NCX_MTP_DEPTH", k.mtp_max_depth)));
    if (const char* v = std::getenv("NCX_SPEC_MTP")) k.spec_mtp = std::atoi(v) != 0;
    k.spec_max_t = env_int("NCX_SPEC_MAXT", k.spec_max_t);
    if (k.spec_max_t < 1) k.spec_max_t = 1;
    if (k.spec_max_t > 8) k.spec_max_t = 8;
    if (const char* v = std::getenv("NCX_SPEC_RHO")) k.spec_rho0 = std::atof(v);
    if (const char* v = std::getenv("NCX_SPEC_SAMPLED")) k.spec_sampled = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_SPEC_MTPGATE")) { k.spec_gate = std::atof(v); k.spec_gate_sampled = k.spec_gate; }
    k.default_tmax = env_int("NCX_TMAX", k.default_tmax);
    k.expert_i8 = env_int("NCX_EXP_I8", k.expert_i8);
    if (const char* v = std::getenv("NCX_CPU_LINK_GBS")) k.cpu_off_link_gbs = (float)std::atof(v);
    k.trunk_dp = env_int("NCX_TRUNK_DP", k.trunk_dp ? 1 : 0) != 0;
    if (const char* v = std::getenv("NCX_DM_SMEM")) k.dm_global = std::atoi(v) == 0;
    if (const char* v = std::getenv("NCX_EXPERT_INT8")) k.expert_int8 = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_EXPERT_F16")) k.expert_f16 = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_GROUPED_F16")) k.grouped_f16 = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_BW")) k.bw_experts = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_WY")) k.gdp_wy = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_WMMA_GEMM")) k.wmma_gemm = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_HIP_LDS_TB")) k.hip_lds_tb = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_DIRECT_PIN")) k.direct_pin = std::atoi(v) != 0;
    if (std::getenv("NCX_NO_GROUPED")) k.grouped_prefill = false;
    if (const char* v = std::getenv("NCX_GROUPED")) k.grouped_prefill = std::atoi(v) != 0;
#if !defined(STRATA_USE_HIP)
    if (const char* v = std::getenv("NCX_GROUPED_DP4A"))
        k.grouped_dp4a = !std::strcmp(v, "1") ? 1 : !std::strcmp(v, "2") ? 2 : 0;
    if (const char* v = std::getenv("NCX_PP_DP4A")) k.pp_dp4a = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_BF16_F32")) k.bf16_f32 = std::atoi(v) != 0;
#endif
    k.grouped_i8 = env_int("NCX_GROUPED_I8", k.grouped_i8);
    if (k.w1_rows_per_warp != 1 && k.w1_rows_per_warp != 2 && k.w1_rows_per_warp != 4) k.w1_rows_per_warp = 4;
    if (k.w2_passes != 1 && k.w2_passes != 2 && k.w2_passes != 4) k.w2_passes = 4;
}

inline void arch_print(const ArchInfo& a, const ArchConfig& k) {
    std::fprintf(stderr,
                 "[ncx] ARCH dev%d %s [pci=%s%s%s]: sm_%d, %d SMs, L2 %.0f MiB, VRAM %.1f GiB (%s) -> class %s, table: %s%s | w1 rows/warp %d, w2 passes %d, graphs %s (T<=%d), "
                 "scratch 1/%d [%d..%d] slots, reserve %.3f GiB, drafting default %s, tmax %d, experts %s\n",
                 a.dev, a.name.c_str(), a.pci_bus_id.empty() ? "?" : a.pci_bus_id.c_str(),
                 a.uuid.empty() ? "" : " uuid=", a.uuid.empty() ? "" : a.uuid.c_str(),
                 a.sm, a.sm_count, a.l2_bytes / 1048576.0, a.vram_bytes / 1073741824.0, a.integrated ? "UMA" : "discrete", arch_class_name(a.cls),
                 k.source, k.measured ? "" : " [UNMEASURED COPY]", k.w1_rows_per_warp, k.w2_passes, k.graphs ? "on" : "off", k.graph_max_t, k.scratch_div,
                 k.scratch_min, k.scratch_max, k.reserve_gib, (k.drafting_default_on || k.spec_mtp) ? "on" : "off", k.default_tmax,
                 k.expert_i8 >= 2 ? "int8 dp4a, 16-bit activations" : (k.expert_i8 == 1 ? "int8 dp4a, int8 activations" : (k.expert_int8 ? "int8 (nc-cuda path)" : "float")));
}

}  // namespace ncx
