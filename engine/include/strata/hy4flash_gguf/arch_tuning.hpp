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
    Pascal = 1,          // sm_61 (GTX 10 / P40 / Titan Xp)
    Volta = 2,           // sm_70 (V100 / Titan V)
    Turing = 3,          // sm_75 (RTX 20 / T4 / RTX 4000)
    Ampere = 4,          // sm_80 (A100 — 128K-safe W8A8)
    Ada = 5,             // sm_89 (RTX 40 / L4 / L40S)
    Hopper = 6,          // sm_90 (H100 / H200)
    BlackwellSmall = 7,  // sm_120 with < 160 SMs (RTX 5060 Ti / 5070 / 5070 Ti / 5080 / PRO 5000)
    BlackwellBig = 8,    // sm_120 with >= 160 SMs (RTX 5090 / RTX PRO 6000)
    Gb10 = 9,            // sm_121 (DGX Spark unified memory aarch64)
    Ampere86 = 10,       // sm_86 / sm_87 (RTX 3060..3090 / A4000 / A6000 — #10804 W8A8=OFF)
};

struct ArchTuning {
    GpuArch arch = GpuArch::Unknown;
    const char* name = "unknown";
    int cc = 0;
    int sm_count = 0;
    bool unified_memory = false;
    double vram_gib = 0.0;

    // Strict per-architecture Wave-B safety gates (16A)
    bool allow_dense_bf16_tc = false;       // direct CUDA_R_16BF GEMM (sm_80+)
    bool allow_dense_w8a8 = false;          // CUBLAS_COMPUTE_32I Q8_0 W8A8 (strictly OFF on sm_86 #10804 & sm_121/UMA!)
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
    bool sm120_q1_0_specialized = false; // dedicated Blackwell sm_120a/sm_121a Q1_0 decode path
    int sm120_q1_0_rows = 0;     // Blackwell specialized Q1_0 rows/warp (BW_BIG != GB10)

    // Grouped prefill GEMM (pgemm/prompt_gemm.cu)
    bool pgemm_use_mma = false;  // sm_80+ mma.sync.aligned int8 tensor cores; sm_61..sm_75 dp4a
    int pgemm_max_cfg = 2;       // 0=64x32, 1=64x64, 2=128x128
    int pgemm_q1_0_max_cfg = 2;  // per-arch tile cap for Q1_0 prefill GEMM

    // Execution & memory defaults (zero env vars required)
    bool decode_graphs_default = true;
    bool use_pdl = false;                 // Programmatic Dependent Launch (sm_90+ only)
    int prefetch_ahead_layers = 1;        // 1-layer-ahead speculative expert prefetch
    int cpu_miss_worker_cap = 12;         // cap CPU workers to avoid DRAM saturation
    double vision_gpu_min_vram_gib = 22.0;// discrete GPUs < 22 GiB default Vision to CPU (0 VRAM)
    double engram_ram_promote_gib = 192.0;// keep Shard 2 on SSD unless surplus RAM >= 192 GiB
    bool auto_mtp_q8 = true;              // quantize blk.42 BF16 -> Q8_0 on load when VRAM < 48 GiB
};

inline ArchTuning arch_tuning_for(int cc, int sm_count, bool integrated, double vram_gib) {
    ArchTuning t{};
    t.cc = cc;
    t.sm_count = sm_count;
    t.unified_memory = integrated;
    t.vram_gib = vram_gib;

    if (cc == 121 || (cc >= 120 && integrated)) {
        // GB10 (DGX Spark): unified LPDDR5X memory, aarch64 host, 48 SMs
        // Safety gate (16A): W8A8=OFF & MXFP8=OFF (KL gate + UMA); direct BF16 TC ON.
        t.arch = GpuArch::Gb10;
        t.name = "gb10";
        t.unified_memory = true;
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = false;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 2;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 2;
        t.mmvq_min_warps = 768;
        t.mmvq_q1_0_min_warps = 768;
        // DGX Spark GB10 (sm_121 UMA) stays off the discrete sm_120a backend (prevents
        // BW_BIG RTX 5090 table misclassification and sm_120a-only cubin crashes) and
        // uses the dedicated GB10 decode_mv.cu / pgemm tuning (R=2, 768w, 64x64 tile).
        t.sm120_q1_0_specialized = false;
        t.sm120_q1_0_rows = 0;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 1;         // 64x64 tile keeps UMA L2 pressure low
        t.decode_graphs_default = true;
        t.use_pdl = true;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 8;
        t.vision_gpu_min_vram_gib = 0.0;  // UMA: GPU vision uses unified pool directly
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = false;
        return t;
    }

    if (cc >= 120) {
        if (sm_count >= 160) {
            // BW_BIG: RTX 5090 (170 SM) / RTX PRO 6000 Blackwell (188 SM)
            t.arch = GpuArch::BlackwellBig;
            t.name = "bw_big";
            t.allow_dense_bf16_tc = true;
            t.allow_dense_w8a8 = true;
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
            t.prefetch_ahead_layers = 1;
            t.cpu_miss_worker_cap = 16;
            t.vision_gpu_min_vram_gib = 22.0;
            t.engram_ram_promote_gib = 192.0;
            t.auto_mtp_q8 = vram_gib < 48.0;
        } else {
            // BW_SMALL: RTX 5050 / 5060 / 5060 Ti / 5070 / 5070 Ti / 5080 / PRO 5000 (< 160 SMs)
            t.arch = GpuArch::BlackwellSmall;
            t.name = "bw_small";
            t.allow_dense_bf16_tc = true;
            t.allow_dense_w8a8 = true;
            t.allow_mxfp8_moe = false;
            t.allow_legacy_tc = false;
            t.allow_async_shared_stream = true;
            t.mmvq_rows_q4k = 4;
            t.mmvq_rows_iq = 4;
            t.mmvq_rows_q8_0 = 4;
            t.mmvq_rows_q1_0 = 4;
            t.mmvq_min_warps = 768;
            t.mmvq_q1_0_min_warps = 768;
            t.sm120_q1_0_specialized = true;
            t.sm120_q1_0_rows = 4;
            t.pgemm_use_mma = true;
            t.pgemm_max_cfg = 2;
            t.pgemm_q1_0_max_cfg = 2;
            t.decode_graphs_default = true;
            t.use_pdl = true;
            t.prefetch_ahead_layers = 1;
            t.cpu_miss_worker_cap = 12;
            t.vision_gpu_min_vram_gib = 22.0;
            t.engram_ram_promote_gib = 80.0;
            t.auto_mtp_q8 = true;
        }
        return t;
    }

    if (cc >= 90) {
        // Hopper (H100 / H200)
        t.arch = GpuArch::Hopper;
        t.name = "hopper";
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = true;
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
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 16;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 48.0;
        return t;
    }

    if (cc >= 89) {
        // Ada Lovelace (RTX 4060..4090 / L4 / L40S)
        t.arch = GpuArch::Ada;
        t.name = "ada";
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = true;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 4;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 4;
        t.mmvq_min_warps = sm_count >= 96 ? 1280 : 768;
        t.mmvq_q1_0_min_warps = sm_count >= 96 ? 1280 : 768;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 2;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 12;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 40.0;
        return t;
    }

    if (cc >= 80) {
        // Strict Ampere split (16A): sm_80 (A100, W8A8=ON) != sm_86/sm_87 (RTX 30 / A4000 / A6000, W8A8=OFF #10804!)
        const bool is_sm80 = (cc == 80);
        t.arch = is_sm80 ? GpuArch::Ampere : GpuArch::Ampere86;
        t.name = is_sm80 ? "ampere_sm80" : "ampere_sm86";
        t.allow_dense_bf16_tc = true;
        t.allow_dense_w8a8 = is_sm80 && !integrated;
        t.allow_mxfp8_moe = false;
        t.allow_legacy_tc = false;
        t.allow_async_shared_stream = true;
        t.mmvq_rows_q4k = 4;
        t.mmvq_rows_iq = 2;
        t.mmvq_rows_q8_0 = 2;
        t.mmvq_rows_q1_0 = 4;
        t.mmvq_min_warps = sm_count >= 68 ? 1024 : 512;
        t.mmvq_q1_0_min_warps = sm_count >= 68 ? 1024 : 512;
        t.pgemm_use_mma = true;
        t.pgemm_max_cfg = 2;
        t.pgemm_q1_0_max_cfg = 2;
        t.decode_graphs_default = true;
        t.use_pdl = false;
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 12;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 40.0;
        return t;
    }

    if (cc >= 75) {
        // Turing (RTX 2060..2080 Ti / T4 / Quadro RTX 4000)
        // Safety guard (920e6f1428): keep ASYNC_SHARED_STREAM=OFF on sm_75.
        t.arch = GpuArch::Turing;
        t.name = "turing";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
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
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 10;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = true;
        return t;
    }

    if (cc >= 70) {
        // Volta (V100 / Titan V)
        t.arch = GpuArch::Volta;
        t.name = "volta";
        t.allow_dense_bf16_tc = false;
        t.allow_dense_w8a8 = false;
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
        t.prefetch_ahead_layers = 1;
        t.cpu_miss_worker_cap = 12;
        t.vision_gpu_min_vram_gib = 22.0;
        t.engram_ram_promote_gib = 192.0;
        t.auto_mtp_q8 = vram_gib < 32.0;
        return t;
    }

    // Pascal (sm_61: GTX 1060..1080 Ti / Tesla P40 / Titan Xp)
    t.arch = cc >= 61 ? GpuArch::Pascal : GpuArch::Unknown;
    t.name = cc >= 61 ? "pascal" : "unknown";
    t.allow_dense_bf16_tc = false;
    t.allow_dense_w8a8 = false;
    t.allow_mxfp8_moe = false;
    t.allow_legacy_tc = false;
    t.allow_async_shared_stream = true;
    t.mmvq_rows_q4k = 2;
    t.mmvq_rows_iq = 1;          // low register pressure on sm_61
    t.mmvq_rows_q8_0 = 1;
    t.mmvq_rows_q1_0 = 1;        // minimal register pressure on sm_61
    t.mmvq_min_warps = 384;
    t.mmvq_q1_0_min_warps = 384;
    t.pgemm_use_mma = false;     // dp4a supported natively on sm_61
    t.pgemm_max_cfg = 1;         // 48 KiB shared memory ceiling on Pascal
    t.pgemm_q1_0_max_cfg = 1;
    t.decode_graphs_default = true;
    t.use_pdl = false;
    t.prefetch_ahead_layers = 1;
    t.cpu_miss_worker_cap = 8;
    t.vision_gpu_min_vram_gib = 22.0;
    t.engram_ram_promote_gib = 192.0;
    t.auto_mtp_q8 = true;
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
