// src/q4lite/q4_moe_cpu_rdna23.hpp - 0-ULP bit-exact Zen 5 AVX-512 hybrid MoE worker pool for STRATA_RDNA23.
//
// Pure host C++20 (no CUDA/HIP headers; belongs to q4lite_core).
// Arithmetic matches q4_moe.cu (row_dot<C, false> + k_act<false>) and q4_moe_cpu.cpp bit-for-bit (0 ULP).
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

// Standalone 0-ULP bitwise parity self-test comparing AVX-512 kernels against q4_moe_cpu.cpp across codes 1..8.
bool rdna23_cpu_moe_selftest(std::string& report);

}  // namespace strata::q4lite::cpu
