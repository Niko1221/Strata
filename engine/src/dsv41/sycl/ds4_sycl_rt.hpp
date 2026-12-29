#pragma once
// engine/src/dsv41/sycl/ds4_sycl_rt.hpp
// Cleanroom Intel Arc SYCL runtime + per-architecture tuning + device IQ tables for strata-dsv41.
// Strict per-architecture separation: Xe2 Battlemage (B70 bmg-g31 / B580 bmg-g21) != LunarLake != Alchemist != spir64.

#include <sycl/sycl.hpp>
#include "strata/dsv41/mv_arch.hpp"
#include "compat/cuda_runtime.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::ds4::sycl_rt {

enum class IntelArch : int {
    Unknown = 0,
    Alchemist = 1,
    LunarLake = 2,
    BmgG21 = 3,
    BmgG31 = 4,
    Xe3 = 5,
};

struct DeviceInfo {
    int index = 0;
    std::string name;
    IntelArch arch = IntelArch::Unknown;
    mv::SyclArch mv_arch = mv::SyclArch::Unknown;
    mv::SyclArchTuning tuning = mv::sycl_arch_tuning(mv::SyclArch::Unknown);
    uint32_t max_compute_units = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_bytes = 0;
    size_t max_work_group_size = 256;
    bool is_uma = false;
    bool is_bmg = false;
    bool is_xe2_plus = false;
    bool has_sg16 = true;
    bool has_sg32 = true;
};

struct Ds4IqTables {
    const uint64_t* iq1s_grid = nullptr;     // [2048]
    const uint32_t* iq1s_grid_gpu = nullptr; // [2048] packed 4-bit nibbles
    const uint64_t* iq2xxs_grid = nullptr;   // [256]
    const uint64_t* iq2xs_grid = nullptr;    // [512]
    const uint64_t* iq2s_grid = nullptr;     // [1024]
    const uint32_t* iq3xxs_grid = nullptr;   // [256]
    const uint32_t* iq3s_grid = nullptr;     // [512]
    const uint8_t*  ksigns_iq2xs = nullptr;  // [128]
    const int8_t*   kvalues_iq4nl = nullptr; // [16]
    const int8_t*   kvalues_fp4 = nullptr;   // [16]
};

struct SpillEntry {
    std::string name;
    uint32_t spill_bytes = 0;
    uint32_t private_bytes = 0;
};

void ensure_sycl_env_init();
int device_count();
int current_device();
void set_current_device(int dev);

sycl::queue& queue_of(int dev = -1);
sycl::queue& queue_from_stream(cudaStream_t s);
int device_from_stream(cudaStream_t s);

const DeviceInfo& device_info(int dev = -1);
const Ds4IqTables& iq_tables_of(int dev = -1);
bool query_vram(int dev, size_t& free_bytes, size_t& total_bytes);
void big_fill_zero(sycl::queue& q, void* ptr, size_t bytes);

size_t audit_all_bundle_spills(int dev = 0, bool print_report = true);
size_t audit_w3_bundle_spills(int dev = 0, size_t* w3_kernel_count_out = nullptr, bool print_report = true);

void launch_pred_proj(int T, const float* x, int D, float* out, cudaStream_t s) noexcept;
void launch_stream_fetch(void* pull, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride,
                         size_t off0, size_t off1, size_t off2, size_t bytes0, size_t bytes1, size_t bytes2,
                         int copy, unsigned long long* plan, unsigned long long* plan2, int k,
                         unsigned long long* wplan, int went, int blocks, cudaStream_t s) noexcept;

// Xe2 Battlemage ESIMD XMX DPAS GEMM fast path for C(m x n) = alpha * A^T * B + beta * C (F16/BF16 -> F32).
bool try_launch_xmx_gemm_tn_f32(sycl::queue& q, int dev, bool is_bf16, int m, int n, int k,
                                float alpha, const uint16_t* A, int lda,
                                const uint16_t* B, int ldb, float beta, float* C, int ldc);

}  // namespace strata::ds4::sycl_rt
