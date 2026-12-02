// engine/include/strata/math/qwen38_loop_rh.hpp
// Riemann Hypothesis (RH)-conditional mathematical primitives and CUDA kernel schedule genome
// for Qwen3.8-Flash-Next Looped (qwen4_exp --loop-adapter) + SakanaAI ShinkaEvolve optimization.
//
// Mathematical foundation (taking RH as axiomatic: all non-trivial zeros of zeta(s) lie on Re(s) = 1/2):
//   1. Littlewood (1912): |sum_{n<=x} lambda(n)| = O(x^{1/2 + eps}) <=> RH, where lambda(n) = (-1)^{Omega(n)}.
//      Provides deterministic quasi-orthogonal sign perturbations for evolutionary kernel search.
//   2. von Koch (1901) critical-line fluctuation bound O(sqrt(N) / ln(N + e)):
//      Governs the noise-resistant hysteresis gate during real-GPU evolutionary benchmarking and
//      the opt-in recurrent-pass contraction floor eps_RH(p) = c_vk / (sqrt(p) * ln(p + e)).
//   3. Odlyzko Zeta-Zero Spectral Phase Phi_RH(t) on Re(rho_k) = 1/2:
//      Provides quasi-periodic anti-resonance for multi-island evolutionary exploration without lock-in.
#pragma once

#include "strata/math/riemann_rh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::math {

/// Hardware-tunable CUDA kernel schedule genome for Qwen3.8-Flash-Next Looped Adapter.
/// Every parameter preserves FP32 mathematical equivalence (within standard FMA rounding <= 1e-4).
struct LoopCudaKernelConfig {
    bool use_baseline = false;    ///< true = stock scalar Strata-AMD-Maxxing kernels (for A/B benchmark)
    int vec_width = 4;            ///< 1 = scalar float, 4 = 128-bit float4 vectorized loads
    int smem_tmp_cache = 1;       ///< 1 = cache tmp[rank] in __shared__ memory before B/combine dot
    int proj_a_tile_r = 4;        ///< 1, 2, 4, or 8 ranks computed cooperatively per block (cuts x reads)
    int block_size_a = 256;       ///< 128, 256, or 512 threads/block for Proj-A / RMSNorm
    int block_size_b = 256;       ///< 128, 256, or 512 threads/block for Proj-B / Combine
    int cublas_min_tok = 8;       ///< token threshold to switch from custom fused kernels to cuBLAS SGEMM
    bool rh_contraction_guard = false; ///< opt-in RH critical-line pass contraction monitor (default OFF)
    double rh_c_vk = 0.1893;      ///< von Koch constant (ShinkaEvolve optimal from riemann_rh.hpp)

    static LoopCudaKernelConfig baseline() noexcept {
        LoopCudaKernelConfig c;
        c.use_baseline = true;
        c.vec_width = 1;
        c.smem_tmp_cache = 0;
        c.proj_a_tile_r = 1;
        c.block_size_a = 256;
        c.block_size_b = 256;
        c.cublas_min_tok = 8;
        c.rh_contraction_guard = false;
        return c;
    }

    static LoopCudaKernelConfig sanitized(LoopCudaKernelConfig c) noexcept {
        c.vec_width = (c.vec_width >= 4) ? 4 : 1;
        c.smem_tmp_cache = (c.smem_tmp_cache != 0) ? 1 : 0;
        if (c.proj_a_tile_r >= 8) c.proj_a_tile_r = 8;
        else if (c.proj_a_tile_r >= 4) c.proj_a_tile_r = 4;
        else if (c.proj_a_tile_r >= 2) c.proj_a_tile_r = 2;
        else c.proj_a_tile_r = 1;
        if (c.block_size_a >= 512) c.block_size_a = 512;
        else if (c.block_size_a >= 256) c.block_size_a = 256;
        else c.block_size_a = 128;
        if (c.block_size_b >= 512) c.block_size_b = 512;
        else if (c.block_size_b >= 256) c.block_size_b = 256;
        else c.block_size_b = 128;
        c.cublas_min_tok = std::clamp(c.cublas_min_tok, 2, 64);
        c.rh_c_vk = std::clamp(c.rh_c_vk, 0.05, 0.50);
        return c;
    }

    /// Parse from STRATA_LOOP_CUDA_CFG env string:
    ///   "baseline" OR "vec=4,smem=1,tile_r=4,bs_a=256,bs_b=256,blas=8"
    static LoopCudaKernelConfig from_spec(const char* spec) noexcept {
        LoopCudaKernelConfig c;
        if (!spec || !*spec) return c;
        if (std::strcmp(spec, "baseline") == 0) return baseline();
        std::string s(spec);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            if (comma == std::string::npos) comma = s.size();
            std::string tok = s.substr(pos, comma - pos);
            size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                std::string k = tok.substr(0, eq);
                std::string v = tok.substr(eq + 1);
                if (k == "baseline") c.use_baseline = (std::atoi(v.c_str()) != 0);
                else if (k == "vec") c.vec_width = std::atoi(v.c_str());
                else if (k == "smem") c.smem_tmp_cache = std::atoi(v.c_str());
                else if (k == "tile_r") c.proj_a_tile_r = std::atoi(v.c_str());
                else if (k == "bs_a") c.block_size_a = std::atoi(v.c_str());
                else if (k == "bs_b") c.block_size_b = std::atoi(v.c_str());
                else if (k == "blas") c.cublas_min_tok = std::atoi(v.c_str());
                else if (k == "rh_guard") c.rh_contraction_guard = (std::atoi(v.c_str()) != 0);
                else if (k == "c_vk") c.rh_c_vk = std::atof(v.c_str());
            }
            pos = comma + 1;
        }
        return sanitized(c);
    }

    std::string to_spec() const {
        if (use_baseline) return "baseline";
        char buf[192];
        std::snprintf(buf, sizeof buf, "vec=%d,smem=%d,tile_r=%d,bs_a=%d,bs_b=%d,blas=%d",
                      vec_width, smem_tmp_cache, proj_a_tile_r, block_size_a, block_size_b, cublas_min_tok);
        return std::string(buf);
    }
};

/// RH von Koch critical-line recurrent-pass contraction floor for pass p >= 1:
///   eps_RH(p) = c_vk / (sqrt(p) * ln(p + e))
/// When relative residual delta_p = ||R^(p) - R^(p-1)||_2 / (||R^(p-1)||_2 + eps) falls below eps_RH(p),
/// further recurrent refinement is below the RH critical-line fluctuation floor.
inline double rh_loop_contraction_floor(int pass_idx, double c_vk = 0.1893) noexcept {
    const double p = std::max(1.0, static_cast<double>(pass_idx));
    return c_vk / (std::sqrt(p) * std::log(p + 2.718281828459045));
}

/// RH von Koch evolutionary acceptance gate: returns true iff improvement (incumbent_us - cand_us)
/// strictly exceeds the critical-line fluctuation floor over the combined variance scale.
inline bool rh_evolution_accept(double incumbent_us, double candidate_us, uint64_t eval_step,
                                double c_vk = 0.1893) noexcept {
    if (candidate_us >= incumbent_us) return false;
    const double gain = incumbent_us - candidate_us;
    const double floor = rh_von_koch_threshold(incumbent_us, candidate_us, eval_step, c_vk);
    return gain > floor;
}

}  // namespace strata::math
