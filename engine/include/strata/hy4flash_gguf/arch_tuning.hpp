// Strict per-architecture NVIDIA tuning table for the Hy4.1-Flash GGUF engine.
// Every GPU generation owns its own explicit profile so tuning for one architecture
// (e.g. Blackwell workstation) can never silently regress another (e.g. Pascal or GB10).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace strata::hy4_flash {

enum class GpuArch : int {
    Unknown = 0,
    PascalGp100 = 1,     // sm_60 (Tesla P100 — fast FP16x2, ZERO __dp4a)
    PascalGp102 = 2,     // sm_61 (GTX 1060..1080 Ti / P40 / Titan Xp — __dp4a, FP32 cublasSgemm, 48 KiB SMEM)
    Volta = 3,           // sm_70 (V100 / Titan V — FP16 HMMA m8n8k4)
    Turing = 4,          // sm_75 (RTX 20 / T4 / RTX 4000 — INT8 TC m8n8k16 allowlisted, ASYNC_SHARED_STREAM=OFF)
    AmpereA100 = 5,      // sm_80 (A100 — 128K-safe W8A8)
    AmpereHigh = 6,      // sm_86 with >= 68 SMs (RTX 3080/3090/A6000 — #10804 W8A8=OFF)
    AmpereTight = 7,     // sm_86/sm_87 with < 68 SMs (RTX 3060/3070/A4000 — #10804 W8A8=OFF)
    AdaHigh = 8,         // sm_89 with >= 100 SMs (RTX 4090 / L40S / RTX 6000 Ada)
    AdaMid = 9,          // sm_89 with 60..99 SMs (RTX 4070 Ti Super / 4080 / 4080 Super / L4)
    AdaTight = 10,       // sm_89 with < 60 SMs (RTX 4060 / 4060 Ti / 4070)
    Hopper = 11,         // sm_90 (H100 / H200)
    BlackwellSmall = 12, // sm_120 with < 64 SMs (RTX 5050 / 5060 / 5060 Ti / 5070)
    BlackwellMid = 13,   // sm_120 with 64..159 SMs (RTX 5070 Ti / 5080 / PRO 4000/4500/5000)
    BlackwellBig = 14,   // sm_120 with >= 160 SMs (RTX 5090 / RTX PRO 6000)
    Gb10 = 15,           // sm_121 (DGX Spark unified memory aarch64 — W8A8=OFF, MXFP8=OFF)
};

struct ArchTuning {
    GpuArch arch = GpuArch::Unknown;
    const char* name = "unknown";
    int cc = 0;
    int sm_count = 0;
    bool unified_memory = false;
    double vram_gib = 0.0;

    // Strict per-architecture Wave-B & Phase-A safety gates (16A / 20 / 21)
    bool allow_dense_bf16_tc = false;       // direct CUDA_R_16BF GEMM (sm_80+)
    bool allow_dense_w8a8 = false;          // CUBLAS_COMPUTE_32I Q8_0 W8A8 (strictly OFF on sm_86 #10804 & sm_121/UMA!)
    bool allow_dense_q8_int8_tc = false;    // exact block-32 Q8_0 x Q8_1 INT8 TC/dp4a dense prefill (sm_61, sm_75; OFF sm_60/sm_80+/sm_121)
    bool allow_bf16_batched_f16 = false;    // bf16_to_f16 + cublasGemmStridedBatchedEx(CUDA_R_16F) (sm_60, sm_70, sm_75)
    bool allow_bf16_f32_sgemm = false;      // bf16_to_f32 + cublasSgemm for BF16 on sm_61 (where FP16 is 1/64x FP32)
    bool allow_mxfp8_moe = false;           // Blackwell sm_120a mxf8f6f4 (strictly BW_BIG >= 160 SMs)
    bool allow_legacy_tc = false;           // Turing sm_75 INT8 TC / Volta sm_70 FP16 HMMA
    bool allow_async_shared_stream = true;  // strictly OFF on Turing sm_75 (920e6f1428 deadlock guard)

    // Decode matvec (own/decode_mv.cu)
    int mmvq_rows_q4k = 4;       // max rows/warp for Q4_K / Q6_K / Q3_K
    int mmvq_rows_iq = 2;        // max rows/warp for IQ2_XXS / IQ3_XXS
    int mmvq_rows_q8_0 = 2;      // max rows/warp for Q8_0
    int mmvq_rows_q1_0 = 4;      // max rows/warp for Q1_0 (1.125 bpw sign-bit experts)
    int mmvq_min_warps = 1024;   // warp fill floor before halving R
    int mmvq_q1_0_min_warps = 1024;  // warp fill floor for Q1_0 decode
    bool sm120_q1_0_specialized = false; // dedicated Blackwell sm_120a Q1_0 decode path (BW_BIG/MID/SMALL, OFF on GB10)
    int sm120_q1_0_rows = 0;     // Blackwell specialized Q1_0 rows/warp (BW_BIG != BW_MID != BW_SMALL != GB10)

    // Grouped prefill GEMM (pgemm/prompt_gemm.cu)
    bool pgemm_use_mma = false;  // sm_80+ mma.sync.aligned int8 tensor cores; sm_61..sm_75 dp4a / legacy TC
    int pgemm_max_cfg = 2;       // 0=64x32, 1=64x64, 2=128x128
    int pgemm_q1_0_max_cfg = 2;  // per-arch tile cap for Q1_0 prefill GEMM

    // Execution, Super-MoE (C1), tight-VRAM reclaim (C2), L2/prefetch (C4/C5/A3) defaults (zero env vars required)
    bool decode_graphs_default = true;
    bool use_pdl = false;                 // Programmatic Dependent Launch (sm_90+ only)
    bool resident_pdl_default = false;    // C5: auto-enable PDL in resident (slices.complete) decode/verify on sm_90+
    int prefetch_ahead_layers = 1;        // 1-layer-ahead speculative expert prefetch
    int cpu_miss_worker_cap = 12;         // C3: cap CPU workers to avoid DRAM saturation
    double vision_gpu_min_vram_gib = 22.0;// discrete GPUs < 22 GiB default Vision to CPU (0 VRAM)
    double engram_ram_promote_gib = 192.0;// keep Shard 2 on SSD unless surplus RAM >= threshold
    bool auto_mtp_q8 = true;              // quantize blk.42 BF16 -> Q8_0 on load when VRAM is limited
    int super_moe_max_tok = 4096;         // C1: Super-MoE batch ladder ceiling (up to 16384)
    int super_moe_cpu_tail_max = 0;       // C1: partial-VRAM non-resident tail-miss CPU offload threshold T_cpu
    int l2_persist_mib = 0;               // A3/C4: cudaAccessPolicyWindow persisting L2 reservation (clamped to hw max)
    int c4_prefetch_experts = 0;          // C4: CPU L3 _mm_prefetch count during GPU MLA on partial-VRAM tiers
    bool host_pin_token_embd = false;     // C2: keep token_embd host-pinned on partial-VRAM <= 32.5 GiB (+375..708 MiB)
    bool quantize_output_q8_tight = false;// C2: load-time Q8_0 output.weight on <= 16.5 GiB (KLD-gated)
    bool bf16_layer_major_state = false;  // ARCH-2/C2: opt-in BF16 lm.host_state (default OFF: preserves FP32 residual parity)
    bool prefer_compact_tier_hr = false;  // C2: 160 MiB tier headroom on <= 16.5 GiB GPUs
    int pcie_bw_probe_mib = 2;            // C3: 2 MiB pinned H2D init probe seeding PcieModel (x8 vs x16)
};

inline ArchTuning arch_tuning_for(int cc, int sm_count, bool integrated, double vram_gib) {
    ArchTuning t{};
    t.cc = cc;
    t.sm_count = sm_count;
    t.unified_memory = integrated;
    t.vram_gib = vram_gib;

    if (cc == 121 || (cc >= 120 && integrated)) {
        // GB10 (DGX Spark): unified LPDDR5X memory, aarch64 host, 48 SMs
        // Safety gate (16A): W8A8=OFF, MXFP8=OFF, I8_KQUANTS/dense_q8_int8=OFF; direct BF16 TC ON.
        t.arch = GpuArch::Gb10;
        t.name = "gb10";
        t.unified_memory = true;
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = false;
        t.allow_dense_q8_int8_tc = false;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 2;
        t.mmvq_min_warps = 768;
        t.mmvq_q1_0_min_warps = 768;
        t.sm120_q1_0_specialized = false;
        t.sm120_q1_0_rows = 0;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 1;         // 64x64 tile keeps UMA L2 pressure low
        t.decode_graphs_default = true;
        t.use_pdl = true;
        t.resident_pdl_default = true;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 8;
        t.vision_gpu_min_vram_gib = 0.0;  // UMA: GPU vision uses unified pool directly
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = false;
        t.super_moe_max_tok = 8192;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 0;
        t.c4_prefetch_experts = 0;
        t.host_pin_token_embd = false;
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 0;
        return t;
    }

    if (cc >= 120) {
        if (sm_count >= 160) {
            // BW_BIG: RTX 5090 (170 SM, 32G) / RTX PRO 6000 Blackwell (188 SM, 96G)
            t.arch = GpuArch::BlackwellBig;
            t.name = "bw_big";
            t.allow_dense_bf16_tc = true;
            t.allow_dense_w8a8 = true;
            t.allow_dense_q8_int8_tc = false;
            t.allow_mxfp8_moe = true;
            t.allow_legacy_tc = false;
            t.allow_async_shared_stream = true;
            t.mmvq_rows_q4k = 4;
            t.mmvq_rows_iq = 4;
            t.mmvq_rows_q8_0 = 2;
            t.mmvq_rows_q1_0 = 4;
            t.mmvq_min_warps = 1536;
            t.mmvq_q1_0_min_warps = 1536;
            t.sm120_q1_0_specialized = true;
            t.sm120_q1_0_rows = 4;
            t.pgemm_use_mma = true;
            t.pgemm_max_cfg = 2;
            t.pgemm_q1_0_max_cfg = 2;
            t.decode_graphs_default = true;
            t.use_pdl = true;
            t.resident_pdl_default = true;
            t.prefetch_ahead_layers = 1;
            t.cpu_miss_worker_cap = 16;
            t.vision_gpu_min_vram_gib = 22.0;
            t.engram_ram_promote_gib = 192.0;
            t.auto_mtp_q8 = vram_gib < 48.0;
            t.super_moe_max_tok = vram_gib >= 48.0 ? 16384 : 4096;  // >=48 GiB uses 16K; 32 GiB RTX 5090 uses 4096 so 2-slot ping-pong + 40/40 Super-MoE fits cleanly!
            t.super_moe_cpu_tail_max = 0;  // Rule-2: sequential CPU tail loop stalls GPU; opt-in via env only
            t.l2_persist_mib = 48;
            t.c4_prefetch_experts = vram_gib < 48.0 ? 8 : 0;
            t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
            t.quantize_output_q8_tight = false;
            t.bf16_layer_major_state = false;
            t.prefer_compact_tier_hr = false;
            t.pcie_bw_probe_mib = 2;
        } else if (sm_count >= 64) {
            // BW_MID: RTX 5070 Ti (70 SM) / RTX 5080 (84 SM) / RTX PRO 4000/4500/5000 (64..159 SMs)
            t.arch = GpuArch::BlackwellMid;
            t.name = "bw_mid";
            t.allow_dense_bf16_tc = true;
            t.allow_dense_w8a8 = true;
            t.allow_dense_q8_int8_tc = false;
            t.allow_mxfp8_moe = false;
            t.allow_legacy_tc = false;
            t.allow_async_shared_stream = true;
            t.mmvq_rows_q4k = 4;
            t.mmvq_rows_iq = 4;
            t.mmvq_rows_q8_0 = 4;
            t.mmvq_rows_q1_0 = 4;
            t.mmvq_min_warps = 1024;
            t.mmvq_q1_0_min_warps = 1024;
            t.sm120_q1_0_specialized = true;
            t.sm120_q1_0_rows = 4;
            t.pgemm_use_mma = true;
            t.pgemm_max_cfg = 2;
            t.pgemm_q1_0_max_cfg = 2;
            t.decode_graphs_default = true;
            t.use_pdl = true;
            t.resident_pdl_default = true;
            t.prefetch_ahead_layers = 1;
            t.cpu_miss_worker_cap = 14;
            t.vision_gpu_min_vram_gib = 22.0;
            t.engram_ram_promote_gib = 128.0;
            t.auto_mtp_q8 = vram_gib < 40.0;
            t.super_moe_max_tok = vram_gib >= 20.0 ? 8192 : 4096;
            t.super_moe_cpu_tail_max = 0;  // Rule-2: sequential CPU tail loop stalls GPU; opt-in via env only
            t.l2_persist_mib = 32;
            t.c4_prefetch_experts = 8;
            t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
            t.quantize_output_q8_tight = false;  // Rule-2: opt-in via STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT=1 (preserves 0-ULP LM head)
            t.bf16_layer_major_state = false;
            t.prefer_compact_tier_hr = false;    // Rule-2 RTX 5080 16G proof: keeping 1536 MiB tier_hr prevents prefill-ring/64K OOM!
            t.pcie_bw_probe_mib = 2;
        } else {
            // BW_SMALL: RTX 5050 / 5060 / 5060 Ti / 5070 (< 64 SMs, 8..16 GB VRAM)
            t.arch = GpuArch::BlackwellSmall;
            t.name = "bw_small";
            t.allow_dense_bf16_tc = true;
            t.allow_dense_w8a8 = true;
            t.allow_dense_q8_int8_tc = false;
            t.allow_mxfp8_moe = false;
            t.allow_legacy_tc = false;
            t.allow_async_shared_stream = true;
            t.mmvq_rows_q4k = 4;
            t.mmvq_rows_iq = 2;
            t.mmvq_rows_q8_0 = 2;
            t.mmvq_rows_q1_0 = 4;
            t.mmvq_min_warps = 512;
            t.mmvq_q1_0_min_warps = 512;
            t.sm120_q1_0_specialized = true;
            t.sm120_q1_0_rows = 2;
            t.pgemm_use_mma = true;
            t.pgemm_max_cfg = 2;
            t.pgemm_q1_0_max_cfg = 1;
            t.decode_graphs_default = true;
            t.use_pdl = true;
            t.resident_pdl_default = true;
            t.prefetch_ahead_layers = 1;
            t.cpu_miss_worker_cap = 12;
            t.vision_gpu_min_vram_gib = 22.0;
            t.engram_ram_promote_gib = 80.0;
            t.auto_mtp_q8 = true;
            t.super_moe_max_tok = 4096;
            t.super_moe_cpu_tail_max = 0;  // Rule-2: sequential CPU tail loop stalls GPU; opt-in via env only
            t.l2_persist_mib = 24;
            t.c4_prefetch_experts = 8;
            t.host_pin_token_embd = true;
            t.quantize_output_q8_tight = false;  // Rule-2: opt-in via STRATA_HY4_FLASH_OUTPUT_Q8_TIGHT=1
            t.bf16_layer_major_state = false;
            t.prefer_compact_tier_hr = false;    // Rule-2 RTX 5080 16G proof: keep 1536 MiB tier_hr
            t.pcie_bw_probe_mib = 2;
        }
        return t;
    }

    if (cc >= 90) {
        // Hopper (H100 / H200)
        t.arch = GpuArch::Hopper;
        t.name = "hopper";
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = true;
        t.allow_dense_q8_int8_tc = false;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 4;
        t.mmvq_rows_iq = 4;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 4;
        t.mmvq_min_warps = 1280;
        t.mmvq_q1_0_min_warps = 1280;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 2;
        t.decode_graphs_default = true;
        t.use_pdl = true;
        t.resident_pdl_default = true;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 16;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 48.0;
        t.super_moe_max_tok = vram_gib >= 48.0 ? 16384 : 4096;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 32;
        t.c4_prefetch_experts = 0;
        t.host_pin_token_embd = false;
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc >= 89) {
        // Strict Ada Lovelace 3-tier split (21-LEGACY A1/A3): AdaHigh >= 100 SMs, AdaMid 60..99, AdaTight < 60
        if (sm_count >= 100) {
            t.arch = GpuArch::AdaHigh;
            t.name = "ada_high";
            t.mmvq_min_warps = 1280;
            t.mmvq_q1_0_min_warps = 1280;
            t.cpu_miss_worker_cap = 14;
            t.super_moe_max_tok = vram_gib >= 48.0 ? 16384 : 4096;  // <=32 GiB stays 4096 so kFfnSc=320 MiB keeps 40/40 Super-MoE layers!
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 48;  // RTX 4090 / L40S / RTX 6000 Ada (72-96 MiB L2)
            t.c4_prefetch_experts = vram_gib < 40.0 ? 8 : 0;
        } else if (sm_count >= 60) {
            t.arch = GpuArch::AdaMid;
            t.name = "ada_mid";
            t.mmvq_min_warps = 768;
            t.mmvq_q1_0_min_warps = 768;
            t.cpu_miss_worker_cap = 12;
            t.super_moe_max_tok = 4096;
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 32;  // RTX 4080 / 4070 Ti Super (48-64 MiB L2)
            t.c4_prefetch_experts = 8;
        } else {
            t.arch = GpuArch::AdaTight;
            t.name = "ada_tight";
            t.mmvq_min_warps = 512;
            t.mmvq_q1_0_min_warps = 512;
            t.cpu_miss_worker_cap = 10;
            t.super_moe_max_tok = 4096;
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 20;  // RTX 4060 / 4060 Ti / 4070 (24-36 MiB L2)
            t.c4_prefetch_experts = 8;
        }
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = true;
        t.allow_dense_q8_int8_tc = false; // Rule-2 RTX 4090 proof: cuBLAS FP16 TC faster (322 vs 321 t/s) & 0.0000 KLD vs 0.3481!
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 4;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 4;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 2;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 40.0;
        t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc >= 80) {
        // Strict Ampere 3-tier split (16A + 21-LEGACY A1/A3):
        // sm_80 (AmpereA100, W8A8=ON) != sm_86/sm_87 (AmpereHigh >= 68 SMs / AmpereTight < 68 SMs, W8A8=OFF #10804!)
        const bool is_sm80 = (cc == 80);
        if (is_sm80) {
            t.arch = GpuArch::AmpereA100;
            t.name = "ampere_a100";
            t.mmvq_min_warps = 1280;
            t.mmvq_q1_0_min_warps = 1280;
            t.cpu_miss_worker_cap = 16;
            t.super_moe_max_tok = 16384;
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 24;
            t.c4_prefetch_experts = 0;
        } else if (sm_count >= 68) {
            t.arch = GpuArch::AmpereHigh;
            t.name = "ampere_high";
            t.mmvq_min_warps = 1024;
            t.mmvq_q1_0_min_warps = 1024;
            t.cpu_miss_worker_cap = 12;
            t.super_moe_max_tok = vram_gib >= 30.0 ? 16384 : 4096;
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 0;
            t.c4_prefetch_experts = vram_gib < 40.0 ? 8 : 0;
        } else {
            t.arch = GpuArch::AmpereTight;
            t.name = "ampere_tight";
            t.mmvq_min_warps = 512;
            t.mmvq_q1_0_min_warps = 512;
            t.cpu_miss_worker_cap = 10;
            t.super_moe_max_tok = 4096;
            t.super_moe_cpu_tail_max = 0;
            t.l2_persist_mib = 0;
            t.c4_prefetch_experts = 8;
        }
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = is_sm80 && !integrated;  // HARD GUARD #10804: strictly OFF on sm_86/sm_87!
        t.allow_dense_q8_int8_tc = false;             // Rule-2: cuBLAS FP16 TC faster & 0-KLD on sm_80+; keep INT8 TC on sm_61/sm_75
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 4;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 4;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 2;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 40.0;
        t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc >= 75) {
        // Turing (RTX 2060..2080 Ti / T4 / Quadro RTX 4000)
        // Safety guard (920e6f1428): keep ASYNC_SHARED_STREAM=OFF on sm_75.
        t.arch = GpuArch::Turing;
        t.name = "turing";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
        t.allow_dense_q8_int8_tc = true;    // A2: exact block-32 Q8_0 via sm_75 m8n8k16 INT8 TC
        t.allow_bf16_batched_f16 = true;    // A2: bf16_to_f16 + batched FP16 HMMA for wk_b/wv_b
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = true;
        t.allow_async_shared_stream = false;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 2;
        t.mmvq_min_warps = 512;
        t.mmvq_q1_0_min_warps = 512;
        t.pgemm_use_mma = false;   // uses pgemm_tc_legacy sm_75 m8n8k16 INT8 TC (allowlisted) or dp4a fallback
        t.pgemm_max_cfg = 1;       // 64x64 fits 64 KiB shared memory cleanly
        t.pgemm_q1_0_max_cfg = 1;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 10;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = true;
        t.super_moe_max_tok = 4096;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 0;
        t.c4_prefetch_experts = 6;
        t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc >= 70) {
        // Volta (V100 / Titan V)
        t.arch = GpuArch::Volta;
        t.name = "volta";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
        t.allow_dense_q8_int8_tc = false;
        t.allow_bf16_batched_f16 = true;    // A2: bf16_to_f16 + batched FP16 HMMA for wk_b/wv_b
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = true;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 2;
        t.mmvq_min_warps = 768;
        t.mmvq_q1_0_min_warps = 768;
        t.pgemm_use_mma = false;   // uses pgemm_tc_legacy sm_70 FP16 HMMA m8n8k4
        t.pgemm_max_cfg = 1;
        t.pgemm_q1_0_max_cfg = 1;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 12;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 32.0;
        t.super_moe_max_tok = 4096;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 0;
        t.c4_prefetch_experts = 6;
        t.host_pin_token_embd = (vram_gib > 0.0 && vram_gib <= 32.5);
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc >= 61) {
        // Pascal GP102/GP104/GP106 (sm_61: GTX 1060..1080 Ti / Tesla P40 / Titan Xp)
        // Native __dp4a, FP16 is 1/64x FP32 -> use FP32 cublasSgemm for BF16 + exact __dp4a Q8_0!
        t.arch = GpuArch::PascalGp102;
        t.name = "pascal_sm61";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
        t.allow_dense_q8_int8_tc = true;    // A2: exact block-32 Q8_0 x Q8_1 via native __dp4a
        t.allow_bf16_batched_f16 = false;
        t.allow_bf16_f32_sgemm = true;      // A2: bf16_to_f32 + cublasSgemm (avoids 1/64x FP16!)
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 2;                 // A2: 2x fewer activation loads on sm_61
        t.mmvq_rows_q8_0 = 4;               // A2: 4x fewer activation loads on sm_61
        t.mmvq_rows_q1_0 = 1;
        t.mmvq_min_warps = 384;
        t.mmvq_q1_0_min_warps = 384;
        t.pgemm_use_mma = false;            // __dp4a supported natively on sm_61
        t.pgemm_max_cfg = 1;                // 48 KiB shared memory ceiling on Pascal
        t.pgemm_q1_0_max_cfg = 1;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 8;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = true;
        t.super_moe_max_tok = 4096;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 0;
        t.c4_prefetch_experts = 6;
        t.host_pin_token_embd = true;
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    if (cc == 60) {
        // Pascal GP100 (sm_60: Tesla P100) — fast 2x FP16x2, ZERO __dp4a!
        t.arch = GpuArch::PascalGp100;
        t.name = "pascal_sm60";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
        t.allow_dense_q8_int8_tc = false;   // ZERO __dp4a on GP100!
        t.allow_bf16_batched_f16 = true;    // fast 2x FP16x2 on GP100!
        t.allow_bf16_f32_sgemm = false;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 1;
        t.mmvq_rows_q8_0 = 1;
        t.mmvq_rows_q1_0 = 1;
        t.mmvq_min_warps = 512;
        t.mmvq_q1_0_min_warps = 512;
        t.pgemm_use_mma = false;
        t.pgemm_max_cfg = 1;
        t.pgemm_q1_0_max_cfg = 1;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.resident_pdl_default = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 10;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = true;
        t.super_moe_max_tok = 4096;
        t.super_moe_cpu_tail_max = 0;
        t.l2_persist_mib = 0;
        t.c4_prefetch_experts = 6;
        t.host_pin_token_embd = true;
        t.quantize_output_q8_tight = false;
        t.bf16_layer_major_state = false;
        t.prefer_compact_tier_hr = false;
        t.pcie_bw_probe_mib = 2;
        return t;
    }

    t.arch = GpuArch::Unknown;
    t.name = "unknown";
    return t;
}

inline ArchTuning detect_arch_tuning(int device = -1) {
#if !defined(STRATA_USE_HIP)
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return arch_tuning_for(0, 0, false, 0.0);
        }
    }
    constexpr int kMaxCachedDev = 32;
    static ArchTuning cached[kMaxCachedDev];
    static std::atomic<std::uint8_t> state[kMaxCachedDev]{};
    if (device >= 0 && device < kMaxCachedDev) {
        const std::uint8_t s = state[device].load(std::memory_order_acquire);
        if (s == 2) return cached[device];
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        cudaGetLastError();
        return arch_tuning_for(0, 0, false, 0.0);
    }
    const int cc = prop.major * 10 + prop.minor;
    const double vram_gib = static_cast<double>(prop.totalGlobalMem) / static_cast<double>(1ull << 30);
    const ArchTuning t = arch_tuning_for(cc, prop.multiProcessorCount, prop.integrated != 0, vram_gib);
    if (device >= 0 && device < kMaxCachedDev) {
        std::uint8_t expected = 0;
        if (state[device].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            cached[device] = t;
            state[device].store(2, std::memory_order_release);
        }
    }
    return t;
#else
    (void) device;
    return arch_tuning_for(0, 0, false, 0.0);
#endif
}

}  // namespace strata::hy4_flash
