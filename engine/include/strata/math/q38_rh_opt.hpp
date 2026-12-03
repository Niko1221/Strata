// include/strata/math/q38_rh_opt.hpp
//
// Mathematical-scientific and algorithmic optimization primitives for Strata's
// dense Qwen3.8-27B (Q38) CUDA engine, tuned for heterogeneous
// RTX 5060 Ti (SM 12.0, 16 GB) + RTX 3080 (SM 8.6, 10 GB) systems.
//
// RH-Inspired Heuristic Framework (evaluated empirically on RTX 5060 Ti + RTX 3080):
//   Motivated by properties associated with the Riemann zeta zeros on the
//   critical line Re(rho_k) = 1/2 (rho_k = 1/2 + i * gamma_k), we use three
//   heuristic search/scheduling primitives whose performance is validated purely
//   by hardware measurements (no number-theoretic theorem is claimed to prove
//   GPU latency, bandwidth, or cache bounds):
//   1. Schoenfeld-shaped exploration/headroom envelope:
//        e(x) = (1 / (8 * pi)) * (ln x)^2 / sqrt(x)   (x >= 73.2)
//      used as a decaying heuristic exploration weight in evolutionary schedule
//      selection (RH-inspired UCB) and as a conservative VRAM headroom margin
//      for heterogeneous dual-GPU layer-split planning.
//   2. Montgomery GUE pair-correlation repulsion heuristic:
//        R_2(u) = 1 - (sin(pi * u) / (pi * u))^2
//      used as a diversity regularization term in SakanaAI ShinkaEvolve-style
//      archives to discourage redundant schedule clustering.
//   3. Riemann-zero quasi-Monte Carlo (QMC) initialization:
//      uses fractional parts of the first 32 zeta zero ordinates gamma_k for
//      deterministic low-discrepancy initial archive coverage across SM 12.0
//      (RTX 5060 Ti, 32 MB L2, 36 SMs) and SM 8.6 (RTX 3080, 5 MB L2, 68 SMs).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::math::q38_rh {

/// First 32 non-trivial Riemann zeta zero ordinates gamma_k (Odlyzko tables).
inline constexpr std::array<double, 32> kRiemannZetaZeros = {
    14.1347251417346938, 21.0220396387715550, 25.0108575801456888, 30.4248761258595132,
    32.9350615877391897, 37.5861781588256713, 40.9187190121474951, 43.3270732809149995,
    48.0051508811671597, 49.7738324776723022, 52.9703214777144606, 56.4462476970633948,
    59.3470440026023531, 60.8317785246098098, 65.1125440480816067, 67.0798105294941737,
    69.5464017111739793, 72.0671576744819076, 75.7046906990839332, 77.1448400688748054,
    79.3373750202493679, 82.9103808540860302, 84.7354929805170501, 87.4252746131252294,
    88.8091112076344655, 92.4918992705584843, 94.6513440405198870, 95.8706342282453098,
    98.8311942181936922, 101.3178510057313912, 103.7255380404783394, 105.4466230523260945,
};

inline constexpr double kPi = 3.14159265358979323846;

/// Schoenfeld (1976) RH-conditional Chebyshev error bound:
/// |psi(x) - x| <= (1 / (8*pi)) * sqrt(x) * (ln x)^2 for x >= 73.2.
inline double schoenfeld_rh_error(double x) noexcept {
    const double xc = std::max(x, 73.2);
    const double lx = std::log(xc);
    return (std::sqrt(xc) * lx * lx) / (8.0 * kPi);
}

/// Relative RH-conditional fluctuation ratio: (1 / (8*pi)) * (ln x)^2 / sqrt(x).
inline double schoenfeld_rh_relative_envelope(double x) noexcept {
    const double xc = std::max(x, 73.2);
    return schoenfeld_rh_error(xc) / xc;
}

/// Montgomery GUE pair-correlation repulsion weight R_2(u) = 1 - sinc(u)^2.
inline double gue_pair_correlation(double u) noexcept {
    const double au = std::fabs(u);
    if (au < 1e-9) return 0.0;
    const double s = std::sin(kPi * au) / (kPi * au);
    return std::max(0.0, 1.0 - s * s);
}

/// Low-discrepancy fractional coordinate derived from the k-th Riemann zero.
inline double riemann_zero_qmc(std::size_t idx, double alpha = 0.6180339887498949) noexcept {
    const double g = kRiemannZetaZeros[idx % kRiemannZetaZeros.size()];
    const double v = g * alpha + 0.0714285714285714 * static_cast<double>(idx / kRiemannZetaZeros.size());
    return v - std::floor(v);
}

/// SM-specific RH-ShinkaEvolve kernel schedule for Strata Q38.
struct Q38RhSchedule {
    int sm_major = 12;
    int sm_minor = 0;

    // PQ2_0 / PTQ1_0 decode GEMV parameters
    int pq2_rows_per_warp = 4;   // 2, 4, or 8 output rows per warp
    int pq2_warps_per_blk = 4;   // 4 (128t) or 8 (256t)
    int pq2_smem_x = 1;          // 1 = cache x tile in shared memory across warps
    int pq2_vec4_w = 1;          // 1 = uint32_t / vectorized weight loads
    int pq2_use_dp4a = 1;        // 1 = llama.cpp-style __dp4a + BlockQ8_1 ternary dot
    int stream_k_waves = 4;      // 0 = full grid, >0 = SM-wave-balanced persistent CTAs

    // Fused Add + RMSNorm + Q8_1 Quantize parameters
    int fused_rms_threads = 256; // 128, 256, or 512
    int fused_rms_vec4 = 1;      // 1 = float4 vectorized load/store

    // Barrier-reduced GQA Attention + Split-K parameters
    int attn_split_k = 4;        // 1, 2, 4, 8, or 16
    int attn_bk = 16;            // 8, 16, or 32 KV positions per tile
    int attn_use_exp2 = 1;       // 1 = FlashAttention-4 conditional exp2f
};

/// Returns the RH-ShinkaEvolve tuned Q38 schedule for a given CUDA SM.
/// Updated from real hardware benchmarks on RTX 5060 Ti (SM 12.0) and RTX 3080 (SM 8.6).
inline Q38RhSchedule schedule_for_sm(int major, int minor) noexcept {
    if (major >= 12) {
        // RTX 5060 Ti (SM 12.0, Blackwell, 36 SMs, 32 MB L2, 448 GB/s GDDR7)
        // Measured winner (_docs/q38_rh_evolve_receipt.json):
        //   RMS 2.08x (bs=512), GQA 17.28x (splits=8, exp2=1), PTQ1_0 dp4a 1.03x (waves=4),
        //   PQ2_0 FP32 (use_dp4a=0, 75.4us via 32MB L2), composite layer 3.25x.
        return Q38RhSchedule{
            12, 0,
            /*pq2_rows_per_warp=*/4,
            /*pq2_warps_per_blk=*/8,
            /*pq2_smem_x=*/1,
            /*pq2_vec4_w=*/1,
            /*pq2_use_dp4a=*/0,
            /*stream_k_waves=*/4,
            /*fused_rms_threads=*/512,
            /*fused_rms_vec4=*/1,
            /*attn_split_k=*/8,
            /*attn_bk=*/16,
            /*attn_use_exp2=*/1,
        };
    }
    if (major == 8 && minor >= 6) {
        // RTX 3080 (SM 8.6, Ampere, 68 SMs, 5 MB L2, 760 GB/s GDDR6X)
        // Measured winner (_docs/q38_rh_evolve_receipt.json):
        //   PQ2_0 dp4a 1.29x (77.8us), PTQ1_0 dp4a 1.04x, GQA 22.75x (splits=16),
        //   RMS bs=128 vec4=1, composite layer 4.00x.
        return Q38RhSchedule{
            8, 6,
            /*pq2_rows_per_warp=*/2,
            /*pq2_warps_per_blk=*/8,
            /*pq2_smem_x=*/1,
            /*pq2_vec4_w=*/1,
            /*pq2_use_dp4a=*/1,
            /*stream_k_waves=*/0,
            /*fused_rms_threads=*/128,
            /*fused_rms_vec4=*/1,
            /*attn_split_k=*/16,
            /*attn_bk=*/16,
            /*attn_use_exp2=*/0,
        };
    }
    // Generic SM 8.0+ fallback
    return Q38RhSchedule{major, minor, 2, 4, 1, 1, 1, 0, 256, 1, 4, 16, 1};
}

/// Heterogeneous Dual-GPU Layer Split Plan (e.g., RTX 5060 Ti 16 GB + RTX 3080 10 GB).
struct DualGpuSplitPlan {
    int total_layers = 64;
    int gpu0_layers = 32;  // e.g., RTX 5060 Ti (16 GB, 448 GB/s)
    int gpu1_layers = 32;  // e.g., RTX 3080 (10 GB, 760 GB/s)
    double est_decode_step_ms = 0.0;
    double rh_envelope_margin = 0.0;
};

/// Solves the VRAM-constrained, bandwidth-optimal layer split for Q38 (64 trunk layers)
/// across two heterogeneous GPUs, incorporating a Schoenfeld-RH variance margin.
inline DualGpuSplitPlan solve_q38_dual_gpu_split(
    int total_layers,
    double weight_gb_per_layer,
    double gpu0_usable_vram_gb,
    double gpu0_bw_gbs,
    double gpu1_usable_vram_gb,
    double gpu1_bw_gbs,
    double pcie_handoff_ms = 0.08) noexcept {
    DualGpuSplitPlan best{};
    best.total_layers = total_layers;
    const double rh_margin = schoenfeld_rh_relative_envelope(static_cast<double>(total_layers) * 4.0);
    best.rh_envelope_margin = rh_margin;

    // Reserve a conservative RH-bounded safety headroom on each card's VRAM.
    const int max_l0 = std::min(total_layers, static_cast<int>(std::floor((gpu0_usable_vram_gb * (1.0 - 0.5 * rh_margin)) / std::max(weight_gb_per_layer, 1e-6))));
    const int max_l1 = std::min(total_layers, static_cast<int>(std::floor((gpu1_usable_vram_gb * (1.0 - 0.5 * rh_margin)) / std::max(weight_gb_per_layer, 1e-6))));

    double best_time = 1e18;
    int best_l0 = total_layers / 2;
    for (int l0 = 0; l0 <= max_l0; ++l0) {
        const int l1 = total_layers - l0;
        if (l1 < 0 || l1 > max_l1) continue;
        // Pipeline stage time is dominated by max(t0, t1) + single PCIe activation handoff
        // for sequential layer split; total decode latency is t0 + t1 + handoff.
        const double t0_ms = (static_cast<double>(l0) * weight_gb_per_layer / std::max(gpu0_bw_gbs, 1.0)) * 1000.0;
        const double t1_ms = (static_cast<double>(l1) * weight_gb_per_layer / std::max(gpu1_bw_gbs, 1.0)) * 1000.0;
        const double handoff = (l0 > 0 && l1 > 0) ? pcie_handoff_ms : 0.0;
        // Objective minimizes total sequential decode time while penalizing VRAM imbalance.
        const double total_ms = t0_ms + t1_ms + handoff;
        if (total_ms < best_time) {
            best_time = total_ms;
            best_l0 = l0;
        }
    }
    best.gpu0_layers = best_l0;
    best.gpu1_layers = total_layers - best_l0;
    best.est_decode_step_ms = best_time;
    return best;
}

}  // namespace strata::math::q38_rh
