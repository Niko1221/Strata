// src/q4lite/q4_moe_cpu_rdna23.hpp - Zen 5 AVX-512 hybrid MoE worker pool for STRATA_RDNA23 (bit-exact against the scalar CPU expert).
//
// Pure host C++20 (no CUDA/HIP headers; belongs to q4lite_core).
// Arithmetic: the scalar CPU expert of q4_moe_cpu.cpp bit for bit (0 ULP; rdna23_cpu_moe_selftest checks it).  That expert is the GPU float path
// of q4_moe.cu (row_dot<C, false> + k_act<false>), not the tensor-core grouped (WMMA) path, so under STRATA_RDNA23_EXACT the engine sends an expert
// here only where the switch-off path runs the float path (q4_engine.cu cpu_ok_exact).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "q4_moe_cpu.hpp"

namespace strata::q4lite::cpu {

// Runtime CPUID + build check for AVX-512F/BW/VL/DQ/VNNI.
bool rdna23_avx512_supported();

// Persistent spin/futex worker pool that computes host-resident routed experts in parallel across physical Zen 5 cores.
class Rdna23CpuMoePool {
public:
    Rdna23CpuMoePool();
    ~Rdna23CpuMoePool();
    Rdna23CpuMoePool(const Rdna23CpuMoePool&) = delete;
    Rdna23CpuMoePool& operator=(const Rdna23CpuMoePool&) = delete;

    bool init(int max_tokens, int top_k, int D, int I, const uint8_t* e8p = nullptr);
    void destroy();
    int num_threads() const { return n_threads_; }

    // Runs all missed pairs (where host_slabs[ridx[p]].body != nullptr, and optionally expert_mask[ridx[p]] != 0).
    // Writes ye_out[p * D .. p * D + D - 1] for each missed pair p, and appends missed pair indices to missed_pairs_out.
    // Returns the number of missed pairs computed.
    int run_layer(const ExpertSlab* host_slabs, int n_exp, const int* ridx, int N, int top_k, int D, int I,
                  const float* xr, float* ye_out, int* missed_pairs_out, const uint8_t* expert_mask = nullptr,
                  float lim = 0.0f, bool post_silu = false);

private:
    struct Impl;
    Impl* p_ = nullptr;
    int n_threads_ = 0;
};

// Self-test: the AVX-512 pool against the scalar CPU expert (q4_moe_cpu.cpp expert_forward), bit for bit, codes 1..8, synthetic slabs.  It does not run
// the GPU: the CPU-expert-equals-GPU-float-path property is q4_moe_cpu.hpp's and is not checked here.
bool rdna23_cpu_moe_selftest(std::string& report);

}  // namespace strata::q4lite::cpu
