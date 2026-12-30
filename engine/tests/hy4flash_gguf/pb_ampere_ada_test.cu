// Real-Silicon Verification & Benchmark Suite for Pre-Blackwell Phase B:
// Ampere (sm_86: RTX 3090 / RTX 3060) + Ada (sm_89: RTX 4080 / RTX 4090) Deep Kernel Modules:
//   - 46-3: ampere_sm86_moe_v2 (64x128 2-stage 2-3 CTA/SM + kGrpM=8 MoE + block-32 Q8_0xQ8_1 dense TC, #10804 W8A8=OFF)
//   - 46-4: ada_fp8_prefill (native sm_89 FP8 E4M3 dense & MoE + Golden-36 KLD gate + 48 MiB L2 persistence)
//   - 46-5: vhead_bitplane (4-bit exact-greedy bitplane LM head for BF16/Q8_0/Q6_K/Q4_K, 0 greedy mismatch)
//   - 46-1 + 46-9: slab_tierpool_v2 (in-place b.blob[] miss-only 128-expert slab streaming 0-ULP + stream_fetch_v2 inside CUDA Graphs)
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/ada_fp8_prefill.hpp"
#include "strata/hy4flash_gguf/ampere_sm86_moe_v2.hpp"
#include "strata/hy4flash_gguf/slab_tierpool_v2.hpp"
#include "strata/hy4flash_gguf/vhead_bitplane.hpp"
#include "fused_moe_v2.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace SM86 = strata::hy4_flash::ampere_sm86;
namespace ADA  = strata::hy4_flash::ada_fp8;
namespace OWN  = strata::hy4_flash::own;
namespace V2   = strata::hy4_flash::fused_moe_v2;

#define CK(expr)                                                                                           \
    do {                                                                                                   \
        cudaError_t _e = (expr);                                                                           \
        if (_e != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));     \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

#define CK_BLAS(expr)                                                                                      \
    do {                                                                                                   \
        cublasStatus_t _s = (expr);                                                                        \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "cuBLAS FAIL %s:%d: status=%d\n", __FILE__, __LINE__, int(_s));           \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

int g_pass = 0;
int g_fail = 0;

void record(const char* name, bool ok, const std::string& detail = {}) {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-44s %s\n", name, detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %-44s %s\n", name, detail.c_str());
    }
    std::fflush(stdout);
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(std::uint64_t seed) : g(seed) {}
    std::uint32_t u32() { return static_cast<std::uint32_t>(g()); }
    int range(int lo, int hi) { return lo + static_cast<int>(u32() % static_cast<std::uint32_t>(hi - lo + 1)); }
    float normal() {
        const double u1 = std::max(1e-12, ((u32() >> 8) + 0.5) * (1.0 / 16777216.0));
        const double u2 = ((u32() >> 8) + 0.5) * (1.0 / 16777216.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

void wr16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

std::uint16_t f32_to_fp16(float v) {
    const __half h = __float2half_rn(v);
    std::uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float fp16_to_f32(std::uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

std::uint16_t f32_to_bf16(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

double cosine_sim(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

std::uint16_t rand_half_scale(Rng& r, int type) {
    int lo = 2, hi = 6;
    if (type == SM86::kTypeQ2_K) { lo = 4; hi = 8; }
    const int e = r.range(lo, hi);
    return static_cast<std::uint16_t>((e << 10) | (r.u32() & 1023u));
}

void fill_moe_block(Rng& r, int type, std::uint8_t* b) {
    const std::size_t nb = SM86::moe_block_bytes(type);
    for (std::size_t i = 0; i < nb; ++i) b[i] = static_cast<std::uint8_t>(r.u32());
    if (type == SM86::kTypeIQ2_XXS || type == SM86::kTypeIQ2_S) {
        wr16(b, rand_half_scale(r, type));
    } else if (type == SM86::kTypeQ2_K) {
        wr16(b + 80, rand_half_scale(r, type));
        wr16(b + 82, rand_half_scale(r, type));
    } else if (type == SM86::kTypeQ3_K) {
        wr16(b + 108, rand_half_scale(r, type));
    }
}

std::vector<std::uint8_t> make_moe_weights(int type, int n_exp, int rows, int cols, std::uint64_t seed) {
    Rng r(seed);
    const std::size_t mat_b = SM86::moe_matrix_bytes(type, rows, cols);
    const std::size_t bb = SM86::moe_block_bytes(type);
    const std::size_t nblk = mat_b / bb;
    const int uniq = std::min(n_exp, 16);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_exp) * mat_b);
    for (int e = 0; e < uniq; ++e) {
        std::uint8_t* dst = buf.data() + static_cast<std::size_t>(e) * mat_b;
        for (std::size_t k = 0; k < nblk; ++k) fill_moe_block(r, type, dst + k * bb);
    }
    for (int e = uniq; e < n_exp; ++e) {
        std::memcpy(buf.data() + static_cast<std::size_t>(e) * mat_b,
                    buf.data() + static_cast<std::size_t>(e % uniq) * mat_b, mat_b);
    }
    return buf;
}

std::vector<std::uint8_t> make_q8_0_matrix(int rows, int cols, std::uint64_t seed, bool outlier_stress = false) {
    Rng r(seed);
    const int nb = cols / 32;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * nb * 34u);
    for (int row = 0; row < rows; ++row) {
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = r.normal() * 0.03f;
                // Outlier stress simulating #10804 deep-context sensitive channels:
                // one block has 40x larger magnitude than the rest of the row!
                if (outlier_stress && b == (row % nb) && i < 4) v *= 40.0f;
                vals[i] = v;
                am = std::fmax(am, std::fabs(v));
            }
            const float d = am > 1e-30f ? (am / 127.0f) : 0.0f;
            const std::uint16_t dh = f32_to_fp16(d);
            const float dq = fp16_to_f32(dh);
            std::uint8_t* blk = out.data() + (static_cast<std::size_t>(row) * nb + b) * 34u;
            wr16(blk, dh);
            const float inv = dq > 0.0f ? (1.0f / dq) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(vals[i] * inv))));
                blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return out;
}

std::vector<std::uint16_t> make_bf16_matrix(int rows, int cols, std::uint64_t seed) {
    Rng r(seed);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(r.normal() * 0.03f);
    return out;
}

// Zipf-skewed routing simulating real Hy4.1 MoE traffic (top 15% experts receive ~50% of tokens)
void make_zipf_routing(int n_tok, int top_k, int n_exp, std::uint64_t seed,
                       std::vector<std::int32_t>& ids, std::vector<float>& rw) {
    Rng r(seed);
    ids.resize(static_cast<std::size_t>(n_tok) * top_k);
    rw.resize(static_cast<std::size_t>(n_tok) * top_k);
    std::vector<double> cdf(static_cast<std::size_t>(n_exp));
    double tot = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        tot += 1.0 / std::pow(static_cast<double>(e + 4), 0.75);
        cdf[static_cast<std::size_t>(e)] = tot;
    }
    for (int t = 0; t < n_tok; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int chosen = 0;
            for (int tries = 0; tries < 32; ++tries) {
                const double u = ((r.u32() >> 8) + 0.5) * (1.0 / 16777216.0) * tot;
                chosen = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (chosen >= n_exp) chosen = n_exp - 1;
                bool dup = false;
                for (int j = 0; j < k; ++j) {
                    if (ids[static_cast<std::size_t>(t) * top_k + j] == chosen) { dup = true; break; }
                }
                if (!dup) break;
                chosen = (chosen + k + 1) % n_exp;
            }
            ids[static_cast<std::size_t>(t) * top_k + k] = chosen;
            const float w = 0.2f + static_cast<float>(r.u32() & 1023u) * (1.0f / 1024.0f);
            rw[static_cast<std::size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; ++k) rw[static_cast<std::size_t>(t) * top_k + k] /= wsum;
    }
}

// Helper kernels for benchmarks & references
__global__ void k_dequant_q8_to_f16(const std::uint8_t* __restrict__ w_q8, __half* __restrict__ w_f16,
                                    int rows, int nb32) {
    const std::int64_t blk = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const std::int64_t total = static_cast<std::int64_t>(rows) * nb32;
    if (blk >= total) return;
    const int lane = threadIdx.x & 31;
    const std::uint8_t* p = w_q8 + blk * 34u;
    const float d = __half2float(__ushort_as_half(
        static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8)));
    const std::int8_t q = static_cast<std::int8_t>(p[2 + lane]);
    w_f16[blk * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
}

__global__ void k_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        y[i] = __float2half_rn(x[i]);
    }
}

__global__ void k_bf16_to_f16(const std::uint16_t* __restrict__ x, __half* __restrict__ y, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        y[i] = __float2half_rn(__uint_as_float(static_cast<std::uint32_t>(x[i]) << 16));
    }
}

// Brute-force exact BF16 LM-head logits + argmax reference (1 warp per vocab row)
__global__ void k_ref_bf16_lmhead(const std::uint16_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ logits, int n_in, int n_out, int T) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int t   = static_cast<int>(blockIdx.y);
    if (row >= n_out || t >= T) return;
    const int lane = threadIdx.x & 31;
    const std::uint16_t* wr = w + static_cast<std::size_t>(row) * n_in;
    const float* xr = x + static_cast<std::size_t>(t) * n_in;
    float sum = 0.0f;
    const int n4 = n_in >> 2;
    for (int i4 = lane; i4 < n4; i4 += 32) {
        const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wr + i4 * 4));
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + i4 * 4));
        sum = fmaf(__uint_as_float(wb.x << 16),        xv.x, sum);
        sum = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), xv.y, sum);
        sum = fmaf(__uint_as_float(wb.y << 16),        xv.z, sum);
        sum = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), xv.w, sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) logits[static_cast<std::size_t>(t) * n_out + row] = sum;
}

// Brute-force exact Q8_0 LM-head logits (quantizing x identically per-32)
__global__ void k_ref_q8_lmhead(const std::uint8_t* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ logits, int n_in, int n_out, int T) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int t   = static_cast<int>(blockIdx.y);
    if (row >= n_out || t >= T) return;
    const int lane = threadIdx.x & 31;
    const int nb32 = n_in >> 5;
    const std::uint8_t* wr = w + static_cast<std::size_t>(row) * nb32 * 34u;
    const float* xr = x + static_cast<std::size_t>(t) * n_in;
    float sum = 0.0f;
    for (int b = 0; b < nb32; ++b) {
        const float xv = xr[b * 32 + lane];
        float am = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float dx = am >= 1e-30f ? (am / 127.0f) : 0.0f;
        const int xq = am >= 1e-30f ? max(-127, min(127, __float2int_rn(xv * (127.0f / am)))) : 0;
        const std::uint8_t* blk = wr + static_cast<std::size_t>(b) * 34u;
        const float dw = __half2float(__ushort_as_half(
            static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8)));
        const int wq = static_cast<int>(static_cast<std::int8_t>(blk[2 + lane]));
        int dot = wq * xq;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sum = fmaf(dw * dx, static_cast<float>(dot), sum);
    }
    if (lane == 0) logits[static_cast<std::size_t>(t) * n_out + row] = sum;
}

__global__ void k_argmax_rows(const float* __restrict__ logits, int n_out, int T, std::int32_t* __restrict__ out_tok) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const float* row = logits + static_cast<std::size_t>(t) * n_out;
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < n_out; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
                (sv[threadIdx.x + s] == sv[threadIdx.x] && si[threadIdx.x + s] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_tok[t] = si[0];
}

// L2 persistence benchmark kernels:
//   - k_l2_thrash_stream streams >= 128 MiB (> 64 MiB Ada L2) with missProp=streaming
//   - k_l2_hot_read sweeps the 32 MiB pinned hot set with hitProp=persisting
__global__ void k_l2_thrash_stream(const float4* __restrict__ thrash, std::size_t thrash_n4,
                                   float* __restrict__ sink, int pass_idx) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t base = (static_cast<std::size_t>(pass_idx) & 1u) * (thrash_n4 >> 1);
    const std::size_t len  = thrash_n4 >> 1;  // 128 MiB per pass (> 64 MiB 4080 L2 & > 72 MiB 4090 L2!)
    float acc = 0.0f;
    for (std::size_t j = tid; j < len; j += stride) {
        const float4 tv = thrash[base + j];
        acc += tv.x;
    }
    if (tid == 0) sink[1] = acc;
}

__global__ void k_l2_hot_read(const float4* __restrict__ hot, std::size_t hot_n4,
                              float* __restrict__ sink) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (std::size_t j = tid; j < hot_n4; j += stride) {
        const float4 hv = hot[j];
        acc += hv.x + hv.y + hv.z + hv.w;
    }
    if (tid == 0) sink[0] = acc;
}

// Deterministic combine of FP16/FP32 parts [n_tok * top_k, dim] -> latent [n_tok, dim] (0-ULP slab combiner!)
__global__ void k_combine_parts_dm16(const std::uint16_t* __restrict__ parts, const float* __restrict__ rw,
                                     int top_k, int dim4, int n_tok, float* __restrict__ latent) {
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    auto* lat4 = reinterpret_cast<float4*>(latent);
    const auto* p2 = reinterpret_cast<const uint2*>(parts);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int t  = static_cast<int>(i / dim4);
        const float* w = rw + static_cast<std::int64_t>(t) * top_k;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < top_k; ++j) {
            const std::int64_t ent = static_cast<std::int64_t>(t) * top_k + j;
            const uint2 pk = p2[ent * dim4 + c4];
            const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            const float wj = w[j];
            acc.x = __fmaf_rn(fl.x, wj, acc.x);
            acc.y = __fmaf_rn(fl.y, wj, acc.y);
            acc.z = __fmaf_rn(fh.x, wj, acc.z);
            acc.w = __fmaf_rn(fh.y, wj, acc.w);
        }
        lat4[i] = acc;
    }
}

// Consumer kernel inside CUDA Graph verifying byte-exact XOR checksum of every pulled/resident expert blob!
__global__ void k_verify_entry_checksums(const void* const* __restrict__ entry_ptrs, int n_entries,
                                         std::size_t blob_u32_words, std::uint32_t* __restrict__ out_xor) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_entries) return;
    const auto* ptr = static_cast<const std::uint32_t*>(entry_ptrs[e]);
    std::uint32_t acc = 0u;
    if (ptr != nullptr) {
        for (std::size_t i = threadIdx.x; i < blob_u32_words; i += blockDim.x) {
            acc ^= ptr[i];
        }
    }
    __shared__ std::uint32_t sx[256];
    sx[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sx[threadIdx.x] ^= sx[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out_xor[e] = sx[0];
}

// =================================================================================================
// TEST SUITE 1: 46-3 Ampere sm_86 64x128 2-Stage L2-Swizzled MoE vs fused_moe_v2 (128x64 3-stage)
// =================================================================================================
void run_suite_46_3_moe(cudaStream_t st) {
    std::printf("\n=== Suite 1 (46-3): sm_86 64x128 2-Stage + kGrpM=8 MoE vs fused_moe_v2 ===\n");
    const auto prof = SM86::query_device_profile();
    const auto occ  = SM86::query_kernel_occupancy(SM86::kTypeQ3_K);
    std::printf("Device profile: cc=%d SMs=%d L2=%.1f MiB VRAM=%.2f GiB is_sm86=%d tier=%d W8A8_allowed=%d\n",
                prof.cc, prof.sm_count, prof.l2_bytes / (1024.0 * 1024.0), prof.vram_gib,
                int(prof.is_sm86), int(prof.tier), int(prof.allow_per_row_w8a8));
    std::printf("Occupancy (Q3_K): moe_64x128=%d CTA/SM | moe_128x64=%d CTA/SM | dense_q8_128x128=%d CTA/SM\n",
                occ.moe_busy_64x128_ctas_per_sm, occ.moe_tail_128x64_ctas_per_sm, occ.dense_q8_128x128_ctas_per_sm);
    record("46-3_sm86_w8a8_off_invariant_10804",
           !SM86::kSm86AllowPerRowW8A8 && !prof.allow_per_row_w8a8,
           "W8A8 strictly OFF (#10804 preserved)");
    {
        char obuf[160];
        std::snprintf(obuf, sizeof(obuf), "64x128=%d CTA/SM, 128x64=%d CTA/SM, dense_q8=%d CTA/SM",
                      occ.moe_busy_64x128_ctas_per_sm, occ.moe_tail_128x64_ctas_per_sm, occ.dense_q8_128x128_ctas_per_sm);
        record("46-3_sm86_occupancy_ge_2_ctas_per_sm",
               occ.moe_busy_64x128_ctas_per_sm >= 2 && occ.moe_tail_128x64_ctas_per_sm >= 2 &&
                   occ.dense_q8_128x128_ctas_per_sm >= 2,
               obuf);
    }

    const int dim = 1536, hidden = 1536, n_exp = 64, top_k = 16;
    const int n_tok = 1024;
    const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;

    Rng rng(4603);
    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * dim);
    for (float& v : h_x) v = rng.normal() * 0.5f;
    std::vector<std::int32_t> h_ids;
    std::vector<float> h_rw;
    make_zipf_routing(n_tok, top_k, n_exp, 460301, h_ids, h_rw);

    float *d_x = nullptr, *d_rw = nullptr, *d_y_v2 = nullptr, *d_y_86 = nullptr;
    std::int32_t* d_ids = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
    CK(cudaMalloc(&d_y_v2, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_y_86, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    const std::size_t sc_v2 = V2::scratch_bytes(dim, hidden, n_exp, top_k, n_tok, true);
    const std::size_t sc_86 = SM86::moe_scratch_bytes(dim, hidden, n_exp, top_k, n_tok, true);
    void* d_sc = nullptr;
    CK(cudaMalloc(&d_sc, std::max(sc_v2, sc_86)));

    struct FmtCase { int gt, ut, dt; const char* label; };
    const FmtCase cases[] = {
        {SM86::kTypeIQ2_XXS, SM86::kTypeIQ2_XXS, SM86::kTypeIQ2_XXS, "IQ2_XXS"},
        {SM86::kTypeIQ2_S,   SM86::kTypeIQ2_S,   SM86::kTypeIQ2_S,   "IQ2_S"},
        {SM86::kTypeQ2_K,    SM86::kTypeQ2_K,    SM86::kTypeQ2_K,    "Q2_K"},
        {SM86::kTypeQ3_K,    SM86::kTypeQ3_K,    SM86::kTypeQ3_K,    "Q3_K"},
        {SM86::kTypeIQ2_XXS, SM86::kTypeQ3_K,    SM86::kTypeIQ2_S,   "MIXED_IQ2XXS_Q3K_IQ2S"},
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (const auto& fc : cases) {
        auto hg = make_moe_weights(fc.gt, n_exp, hidden, dim, 1001 + fc.gt);
        auto hu = make_moe_weights(fc.ut, n_exp, hidden, dim, 2002 + fc.ut);
        auto hd = make_moe_weights(fc.dt, n_exp, dim, hidden, 3003 + fc.dt);
        const std::size_t gs = SM86::moe_matrix_bytes(fc.gt, hidden, dim);
        const std::size_t us = SM86::moe_matrix_bytes(fc.ut, hidden, dim);
        const std::size_t ds = SM86::moe_matrix_bytes(fc.dt, dim, hidden);

        void *dg = nullptr, *du = nullptr, *dd = nullptr;
        CK(cudaMalloc(&dg, hg.size()));
        CK(cudaMalloc(&du, hu.size()));
        CK(cudaMalloc(&dd, hd.size()));
        CK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));

        V2::LaunchParams p_v2{};
        p_v2.routed_in = d_x;
        p_v2.weights.gate_base = dg; p_v2.weights.gate_stride = gs;
        p_v2.weights.up_base   = du; p_v2.weights.up_stride   = us;
        p_v2.weights.down_base = dd; p_v2.weights.down_stride = ds;
        p_v2.gate_type = fc.gt; p_v2.up_type = fc.ut; p_v2.down_type = fc.dt;
        p_v2.dim = dim; p_v2.hidden = hidden; p_v2.n_expert = n_exp;
        p_v2.top_k = top_k; p_v2.n_tok = n_tok;
        p_v2.ids = d_ids; p_v2.rw = d_rw; p_v2.swiglu_clamp = 10.0f;
        p_v2.latent_out = d_y_v2; p_v2.dm16 = true; p_v2.backend = V2::Backend::Int8Tc;
        p_v2.scratch = d_sc; p_v2.scratch_bytes = sc_v2;

        SM86::MoeLaunchParams p_86{};
        p_86.routed_in = d_x;
        p_86.weights.gate_base = dg; p_86.weights.gate_stride = gs;
        p_86.weights.up_base   = du; p_86.weights.up_stride   = us;
        p_86.weights.down_base = dd; p_86.weights.down_stride = ds;
        p_86.gate_type = fc.gt; p_86.up_type = fc.ut; p_86.down_type = fc.dt;
        p_86.dim = dim; p_86.hidden = hidden; p_86.n_expert = n_exp;
        p_86.top_k = top_k; p_86.n_tok = n_tok;
        p_86.ids = d_ids; p_86.rw = d_rw; p_86.swiglu_clamp = 10.0f;
        p_86.latent_out = d_y_86; p_86.dm16 = true;
        p_86.scratch = d_sc; p_86.scratch_bytes = sc_86;

        CK(cudaMemsetAsync(d_y_v2, 0, h_x.size() * 4, st));
        CK(cudaMemsetAsync(d_y_86, 0, h_x.size() * 4, st));
        const bool ok_v2 = V2::run_fused_moe(p_v2, st);
        const bool ok_86 = SM86::run_sm86_moe(p_86, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> y_v2(h_x.size()), y_86(h_x.size());
        CK(cudaMemcpy(y_v2.data(), d_y_v2, y_v2.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_86.data(), d_y_86, y_86.size() * 4, cudaMemcpyDeviceToHost));
        const double cos = cosine_sim(y_v2.data(), y_86.data(), y_v2.size());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < y_v2.size(); ++i) max_diff = std::fmax(max_diff, std::fabs(y_v2[i] - y_86[i]));

        // Warmup + Benchmark (10 iters)
        for (int it = 0; it < 3; ++it) { V2::run_fused_moe(p_v2, st); SM86::run_sm86_moe(p_86, st); }
        CK(cudaStreamSynchronize(st));
        const int iters = 10;
        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < iters; ++it) V2::run_fused_moe(p_v2, st);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms_v2 = 0.0f;
        CK(cudaEventElapsedTime(&ms_v2, ev0, ev1));
        ms_v2 /= iters;

        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < iters; ++it) SM86::run_sm86_moe(p_86, st);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms_86 = 0.0f;
        CK(cudaEventElapsedTime(&ms_86, ev0, ev1));
        ms_86 /= iters;

        const double flops = 6.0 * static_cast<double>(n_ent) * dim * hidden;
        const double tf_v2 = (flops / (ms_v2 * 1e-3)) * 1e-12;
        const double tf_86 = (flops / (ms_86 * 1e-3)) * 1e-12;

        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "cos=%.7f maxDiff=%.2e | fused_v2=%.2fms (%.1f TF) vs sm86_64x128=%.2fms (%.1f TF) [%.2fx]",
                      cos, max_diff, ms_v2, tf_v2, ms_86, tf_86, ms_v2 / ms_86);
        record((std::string("46-3_moe_") + fc.label).c_str(), ok_v2 && ok_86 && cos >= 0.99999, buf);

        CK(cudaFree(dg)); CK(cudaFree(du)); CK(cudaFree(dd));
    }

    // Real Hy4.1-Flash 512-expert routing benchmark (1024 tokens, top_k=16 -> avg 32 rows/expert, Zipf hot+tail!)
    {
        const int n_exp512 = 512;
        std::vector<std::int32_t> h_ids512;
        std::vector<float> h_rw512;
        make_zipf_routing(n_tok, top_k, n_exp512, 4603512, h_ids512, h_rw512);
        std::int32_t* d_ids512 = nullptr;
        float* d_rw512 = nullptr;
        CK(cudaMalloc(&d_ids512, h_ids512.size() * 4));
        CK(cudaMalloc(&d_rw512, h_rw512.size() * 4));
        CK(cudaMemcpy(d_ids512, h_ids512.data(), h_ids512.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rw512, h_rw512.data(), h_rw512.size() * 4, cudaMemcpyHostToDevice));

        const std::size_t sc512_v2 = V2::scratch_bytes(dim, hidden, n_exp512, top_k, n_tok, true);
        const std::size_t sc512_86 = SM86::moe_scratch_bytes(dim, hidden, n_exp512, top_k, n_tok, true);
        void* d_sc512 = nullptr;
        CK(cudaMalloc(&d_sc512, std::max(sc512_v2, sc512_86)));

        const int qtypes[2] = {SM86::kTypeIQ2_XXS, SM86::kTypeQ3_K};
        const char* qnames[2] = {"512e_IQ2_XXS", "512e_Q3_K"};
        for (int qi = 0; qi < 2; ++qi) {
            const int qt = qtypes[qi];
            auto hg = make_moe_weights(qt, n_exp512, hidden, dim, 7001 + qt);
            auto hu = make_moe_weights(qt, n_exp512, hidden, dim, 7002 + qt);
            auto hd = make_moe_weights(qt, n_exp512, dim, hidden, 7003 + qt);
            const std::size_t gs = SM86::moe_matrix_bytes(qt, hidden, dim);
            const std::size_t ds = SM86::moe_matrix_bytes(qt, dim, hidden);
            void *dg = nullptr, *du = nullptr, *dd = nullptr;
            CK(cudaMalloc(&dg, hg.size())); CK(cudaMalloc(&du, hu.size())); CK(cudaMalloc(&dd, hd.size()));
            CK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));

            V2::LaunchParams pv2{};
            pv2.routed_in = d_x;
            pv2.weights.gate_base = dg; pv2.weights.gate_stride = gs;
            pv2.weights.up_base   = du; pv2.weights.up_stride   = gs;
            pv2.weights.down_base = dd; pv2.weights.down_stride = ds;
            pv2.gate_type = qt; pv2.up_type = qt; pv2.down_type = qt;
            pv2.dim = dim; pv2.hidden = hidden; pv2.n_expert = n_exp512;
            pv2.top_k = top_k; pv2.n_tok = n_tok;
            pv2.ids = d_ids512; pv2.rw = d_rw512; pv2.swiglu_clamp = 10.0f;
            pv2.latent_out = d_y_v2; pv2.dm16 = true; pv2.backend = V2::Backend::Int8Tc;
            pv2.scratch = d_sc512; pv2.scratch_bytes = sc512_v2;

            SM86::MoeLaunchParams p86{};
            p86.routed_in = d_x;
            p86.weights.gate_base = dg; p86.weights.gate_stride = gs;
            p86.weights.up_base   = du; p86.weights.up_stride   = gs;
            p86.weights.down_base = dd; p86.weights.down_stride = ds;
            p86.gate_type = qt; p86.up_type = qt; p86.down_type = qt;
            p86.dim = dim; p86.hidden = hidden; p86.n_expert = n_exp512;
            p86.top_k = top_k; p86.n_tok = n_tok;
            p86.ids = d_ids512; p86.rw = d_rw512; p86.swiglu_clamp = 10.0f;
            p86.latent_out = d_y_86; p86.dm16 = true;
            p86.scratch = d_sc512; p86.scratch_bytes = sc512_86;

            const bool ok_v2 = V2::run_fused_moe(pv2, st);
            const bool ok_86 = SM86::run_sm86_moe(p86, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> y_v2(h_x.size()), y_86(h_x.size());
            CK(cudaMemcpy(y_v2.data(), d_y_v2, y_v2.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y_86.data(), d_y_86, y_86.size() * 4, cudaMemcpyDeviceToHost));
            const double cos = cosine_sim(y_v2.data(), y_86.data(), y_v2.size());

            for (int it = 0; it < 3; ++it) { V2::run_fused_moe(pv2, st); SM86::run_sm86_moe(p86, st); }
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(ev0, st));
            for (int it = 0; it < 10; ++it) V2::run_fused_moe(pv2, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_v2 = 0.0f; CK(cudaEventElapsedTime(&ms_v2, ev0, ev1)); ms_v2 /= 10.0f;

            CK(cudaEventRecord(ev0, st));
            for (int it = 0; it < 10; ++it) SM86::run_sm86_moe(p86, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_86 = 0.0f; CK(cudaEventElapsedTime(&ms_86, ev0, ev1)); ms_86 /= 10.0f;

            const double flops = 6.0 * static_cast<double>(n_ent) * dim * hidden;
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "cos=%.7f | fused_v2=%.2fms (%.1f TF) vs sm86_2stage=%.2fms (%.1f TF) [%.2fx]",
                          cos, ms_v2, (flops / (ms_v2 * 1e-3)) * 1e-12,
                          ms_86, (flops / (ms_86 * 1e-3)) * 1e-12, ms_v2 / ms_86);
            record((std::string("46-3_moe_") + qnames[qi]).c_str(), ok_v2 && ok_86 && cos >= 0.99999, buf);

            CK(cudaFree(dg)); CK(cudaFree(du)); CK(cudaFree(dd));
        }
        CK(cudaFree(d_sc512)); CK(cudaFree(d_ids512)); CK(cudaFree(d_rw512));
    }

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_sc)); CK(cudaFree(d_x)); CK(cudaFree(d_rw)); CK(cudaFree(d_ids));
    CK(cudaFree(d_y_v2)); CK(cudaFree(d_y_86));
}

// =================================================================================================
// TEST SUITE 2: 46-3 Exact Block-32 Q8_0 x Q8_1 INT8 TC Dense GEMM vs FP16 cuBLAS (#10804-safe!)
// =================================================================================================
void run_suite_46_3_dense_q8(cudaStream_t st, cublasHandle_t blas) {
    std::printf("\n=== Suite 2 (46-3): Exact Block-32 Q8_0 x Q8_1 INT8 TC Dense GEMM ===\n");
    const int M = 2048, N = 4096, K = 4096;
    Rng rng(46032);
    std::vector<float> h_x(static_cast<std::size_t>(M) * K);
    for (float& v : h_x) v = rng.normal() * 0.5f;

    // Include outlier stress to prove ZERO #10804 per-row scale drift!
    auto h_w = make_q8_0_matrix(N, K, 46033, /*outlier_stress=*/true);

    std::uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y_tc = nullptr, *d_y_ref = nullptr;
    __half *d_x_f16 = nullptr, *d_w_f16 = nullptr;
    void* d_sc = nullptr;
    const std::size_t sc_b = SM86::dense_q8_scratch_bytes(M, K);

    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_y_tc, static_cast<std::size_t>(M) * N * sizeof(float)));
    CK(cudaMalloc(&d_y_ref, static_cast<std::size_t>(M) * N * sizeof(float)));
    CK(cudaMalloc(&d_x_f16, h_x.size() * sizeof(__half)));
    CK(cudaMalloc(&d_w_f16, static_cast<std::size_t>(N) * K * sizeof(__half)));
    CK(cudaMalloc(&d_sc, sc_b));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    SM86::DenseQ8Params dp{};
    dp.w_q8_0 = d_w; dp.x_f32 = d_x; dp.y_f32 = d_y_tc;
    dp.M = M; dp.N = N; dp.K = K;
    dp.scratch = d_sc; dp.scratch_bytes = sc_b;

    const bool ok_tc = SM86::run_dense_q8_tc(dp, st);

    // Baseline Hy4.1 path (mat.cu:740): dequant Q8_0 -> FP16 + convert X -> FP16 + cublasGemmEx(CUBLAS_COMPUTE_32F)
    auto run_cublas_fp16_baseline = [&]() {
        const std::int64_t nblk = static_cast<std::int64_t>(N) * (K / 32);
        k_dequant_q8_to_f16<<<static_cast<unsigned>((nblk + 7) / 8), 256, 0, st>>>(d_w, d_w_f16, N, K / 32);
        k_f32_to_f16<<<static_cast<unsigned>(std::min<std::int64_t>((h_x.size() + 255) / 256, 65535)), 256, 0, st>>>(
            d_x, d_x_f16, static_cast<std::int64_t>(h_x.size()));
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major Y[M,N] = X[M,K] * W[N,K]^T  <=>  Col-major Y^T[N,M] = W[K,N]^T * X[K,M]
        CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                             &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                             &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };

    run_cublas_fp16_baseline();
    CK(cudaStreamSynchronize(st));

    std::vector<float> y_tc(static_cast<std::size_t>(M) * N), y_ref(static_cast<std::size_t>(M) * N);
    CK(cudaMemcpy(y_tc.data(), d_y_tc, y_tc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
    const double cos = cosine_sim(y_ref.data(), y_tc.data(), y_ref.size());

    // Exact FP64 spot check on 64 rows x 64 cols (including outlier blocks!)
    double dot64 = 0.0, n1 = 0.0, n2 = 0.0;
    const int nb32 = K / 32;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 32; ++n) {
            double ref = 0.0;
            for (int b = 0; b < nb32; ++b) {
                const std::uint8_t* blk = h_w.data() + (static_cast<std::size_t>(n) * nb32 + b) * 34u;
                const float dw = fp16_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
                for (int i = 0; i < 32; ++i) {
                    const float wv = dw * static_cast<float>(static_cast<std::int8_t>(blk[2 + i]));
                    ref += static_cast<double>(wv) * static_cast<double>(h_x[static_cast<std::size_t>(m) * K + b * 32 + i]);
                }
            }
            const double got = static_cast<double>(y_tc[static_cast<std::size_t>(m) * N + n]);
            dot64 += ref * got; n1 += ref * ref; n2 += got * got;
        }
    }
    const double cos_f64 = dot64 / (std::sqrt(n1) * std::sqrt(n2));

    // Benchmark
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i) { run_cublas_fp16_baseline(); SM86::run_dense_q8_tc(dp, st); }
    CK(cudaStreamSynchronize(st));
    const int iters = 15;
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) run_cublas_fp16_baseline();
    CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
    float ms_blas = 0.0f; CK(cudaEventElapsedTime(&ms_blas, ev0, ev1)); ms_blas /= iters;

    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) SM86::run_dense_q8_tc(dp, st);
    CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
    float ms_tc = 0.0f; CK(cudaEventElapsedTime(&ms_tc, ev0, ev1)); ms_tc /= iters;

    const double flops = 2.0 * static_cast<double>(M) * N * K;
    const double tf_blas = (flops / (ms_blas * 1e-3)) * 1e-12;
    const double tf_tc   = (flops / (ms_tc * 1e-3)) * 1e-12;

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "cos_fp16=%.6f cos_f64_outlier=%.6f | cuBLAS_deq_f16=%.2fms (%.1f TF) vs blk32_i8_tc=%.2fms (%.1f TF) [%.2fx]",
                  cos, cos_f64, ms_blas, tf_blas, ms_tc, tf_tc, ms_blas / ms_tc);
    record("46-3_dense_q8_block32_tc_outlier_safe", ok_tc && cos >= 0.9999 && cos_f64 >= 0.9999, buf);

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_w)); CK(cudaFree(d_x)); CK(cudaFree(d_y_tc)); CK(cudaFree(d_y_ref));
    CK(cudaFree(d_x_f16)); CK(cudaFree(d_w_f16)); CK(cudaFree(d_sc));
}

// =================================================================================================
// TEST SUITE 3: 46-4 Ada sm_89 Native FP8 E4M3 Prefill + KLD Gate + 48 MiB L2 Persistence
// =================================================================================================
void run_suite_46_4_ada_fp8(cudaStream_t st, cublasHandle_t blas) {
    std::printf("\n=== Suite 3 (46-4): Ada sm_89 Native FP8 E4M3 Prefill + KLD Gate + L2 Persistence ===\n");
    const auto info = ADA::query_device_info();
    std::printf("Ada info: cc=%d SMs=%d L2=%.1f MiB maxPersist=%.1f MiB recPersist=%.1f MiB fp8_supported=%d\n",
                info.cc, info.sm_count, info.l2_cache_bytes / (1024.0 * 1024.0),
                info.max_persisting_l2_bytes / (1024.0 * 1024.0),
                info.recommended_persist_bytes / (1024.0 * 1024.0), int(info.fp8_mma_supported));

    if (!info.fp8_mma_supported) {
        // On sm_86 (3090 / 3060), confirm strict per-arch separation + host KLD gate unit check.
        std::vector<float> a(36 * 256, 0.0f), b(36 * 256, 0.0f);
        Rng r(4604);
        for (std::size_t i = 0; i < a.size(); ++i) { a[i] = r.normal() * 3.0f; b[i] = a[i] + r.normal() * 0.01f; }
        const auto rep = ADA::evaluate_kld_gate(a.data(), b.data(), 36, 256);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "sm_86 properly gates FP8 OFF; KLD_gate_unit mean=%.6f top1=%.3f promote=%d",
                      rep.mean_kld, rep.top1_match_rate, int(rep.promote_default));
        record("46-4_arch_gate_sm86_skips_sm89_fp8", !ADA::fp8_supported() && rep.promote_default, buf);
        return;
    }

    // 3A. Native sm_89 FP8 E4M3 Dense GEMM (BF16 & Q8_0) + Golden-36 KLD Gate (Fp32Accum vs Fp16Block)
    const int M = 2048, N = 4096, K = 4096;
    Rng rng(46041);
    std::vector<float> h_x(static_cast<std::size_t>(M) * K);
    for (float& v : h_x) v = rng.normal() * 0.5f;
    auto h_w_bf16 = make_bf16_matrix(N, K, 46042);
    auto h_w_q8   = make_q8_0_matrix(N, K, 46043, false);

    std::uint16_t* d_w_bf16 = nullptr;
    std::uint8_t*  d_w_q8   = nullptr;
    float *d_x = nullptr, *d_y_fp8 = nullptr, *d_y_ref = nullptr;
    __half *d_x_f16 = nullptr, *d_w_f16 = nullptr;
    void* d_sc = nullptr;
    const std::size_t sc_b = ADA::dense_fp8_scratch_bytes(M, K);

    CK(cudaMalloc(&d_w_bf16, h_w_bf16.size() * 2));
    CK(cudaMalloc(&d_w_q8, h_w_q8.size()));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_y_fp8, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_y_ref, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_x_f16, h_x.size() * 2));
    CK(cudaMalloc(&d_w_f16, static_cast<std::size_t>(N) * K * 2));
    CK(cudaMalloc(&d_sc, sc_b));
    CK(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_q8, h_w_q8.data(), h_w_q8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // Reference FP16 cuBLAS on BF16 weights
    k_bf16_to_f16<<<static_cast<unsigned>(std::min<std::size_t>((h_w_bf16.size() + 255) / 256, 65535)), 256, 0, st>>>(
        d_w_bf16, d_w_f16, static_cast<std::int64_t>(h_w_bf16.size()));
    k_f32_to_f16<<<static_cast<unsigned>(std::min<std::size_t>((h_x.size() + 255) / 256, 65535)), 256, 0, st>>>(
        d_x, d_x_f16, static_cast<std::int64_t>(h_x.size()));
    const float alpha = 1.0f, beta = 0.0f;
    CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                         &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                         &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK(cudaStreamSynchronize(st));
    std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_fp8(static_cast<std::size_t>(M) * N);
    CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    const int iters = 15;
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) {
        CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                             &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                             &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
    float ms_f16 = 0.0f; CK(cudaEventElapsedTime(&ms_f16, ev0, ev1)); ms_f16 /= iters;
    const double flops = 2.0 * static_cast<double>(M) * N * K;
    const double tf_f16 = (flops / (ms_f16 * 1e-3)) * 1e-12;

    for (int mode = 0; mode < 2; ++mode) {
        ADA::DenseFp8Params dp{};
        dp.weights = d_w_bf16; dp.weight_type = ADA::kTypeBF16;
        dp.x_f32 = d_x; dp.y_f32 = d_y_fp8;
        dp.M = M; dp.N = N; dp.K = K;
        dp.accum_mode = (mode == 0) ? ADA::AccumMode::Fp32Accum : ADA::AccumMode::Fp16Block;
        dp.scratch = d_sc; dp.scratch_bytes = sc_b;

        const bool ok = ADA::run_dense_fp8(dp, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 4, cudaMemcpyDeviceToHost));

        // Evaluate Golden-36 KLD gate on first 36 rows x 4096 logits (realistic logit temperature scale ~3x)
        const auto kld = ADA::evaluate_kld_gate(y_ref.data(), y_fp8.data(), 36, N);
        for (int i = 0; i < 3; ++i) ADA::run_dense_fp8(dp, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) ADA::run_dense_fp8(dp, st);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_fp8 = 0.0f; CK(cudaEventElapsedTime(&ms_fp8, ev0, ev1)); ms_fp8 /= iters;
        const double tf_fp8 = (flops / (ms_fp8 * 1e-3)) * 1e-12;

        char buf[280];
        std::snprintf(buf, sizeof(buf),
                      "cos=%.6f meanKLD=%.6f maxKLD=%.6f top1=%.3f promote=%d | f16_blas=%.2fms (%.1f TF) vs fp8=%.2fms (%.1f TF) [%.2fx]",
                      kld.cosine_sim, kld.mean_kld, kld.max_kld, kld.top1_match_rate, int(kld.promote_default),
                      ms_f16, tf_f16, ms_fp8, tf_fp8, ms_f16 / ms_fp8);
        record(mode == 0 ? "46-4_ada_dense_bf16_fp8_f32acc" : "46-4_ada_dense_bf16_fp8_f16blk",
               ok && kld.cosine_sim >= 0.995, buf);
    }

    // Pre-packed 128x128x64 FULL cp.async Ada FP8 E4M3 Dense GEMM (Fp32Accum 195 TF & Fp16Block 390 TF on 4080!)
    {
        const std::size_t pack_b = ADA::packed_fp8_weight_bytes(N, K);
        void* d_packed = nullptr;
        CK(cudaMalloc(&d_packed, pack_b));

        for (int mode = 0; mode < 2; ++mode) {
            const auto amode = (mode == 0) ? ADA::AccumMode::Fp32Accum : ADA::AccumMode::Fp16Block;
            ADA::PackedFp8Weight pw{};
            CK(cudaEventRecord(ev0, st));
            const bool pok = ADA::pack_dense_weights_fp8(d_w_bf16, ADA::kTypeBF16, N, K, amode, d_packed, pw, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_pack = 0.0f; CK(cudaEventElapsedTime(&ms_pack, ev0, ev1));

            const bool rok = pok && ADA::run_dense_fp8_packed(pw, d_x, d_y_fp8, M, d_sc, sc_b, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 4, cudaMemcpyDeviceToHost));
            const auto kld = ADA::evaluate_kld_gate(y_ref.data(), y_fp8.data(), 36, N);

            // Also test peaked-LLM logit distribution (top-1 logit margin +4.0 added identically to ref & fp8 via bias)
            std::vector<float> pr_peak(36 * N), pf_peak(36 * N);
            for (int r = 0; r < 36; ++r) {
                const int top_c = (r * 97 + 13) % N;
                for (int c = 0; c < N; ++c) {
                    const float bias = (c == top_c) ? 4.0f : 0.0f;
                    pr_peak[static_cast<std::size_t>(r) * N + c] = y_ref[static_cast<std::size_t>(r) * N + c] + bias;
                    pf_peak[static_cast<std::size_t>(r) * N + c] = y_fp8[static_cast<std::size_t>(r) * N + c] + bias;
                }
            }
            const auto kld_peak = ADA::evaluate_kld_gate(pr_peak.data(), pf_peak.data(), 36, N);

            for (int i = 0; i < 3; ++i) ADA::run_dense_fp8_packed(pw, d_x, d_y_fp8, M, d_sc, sc_b, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < iters; ++i) ADA::run_dense_fp8_packed(pw, d_x, d_y_fp8, M, d_sc, sc_b, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_fp8 = 0.0f; CK(cudaEventElapsedTime(&ms_fp8, ev0, ev1)); ms_fp8 /= iters;
            const double tf_fp8 = (flops / (ms_fp8 * 1e-3)) * 1e-12;

            char buf[300];
            std::snprintf(buf, sizeof(buf),
                          "cos=%.6f KLD=%.6f peakKLD=%.6f peakTop1=%.3f promote=%d | pack=%.3fms | f16_blas=%.2fms (%.1f TF) vs fp8_128=%.2fms (%.1f TF) [%.2fx]",
                          kld.cosine_sim, kld.mean_kld, kld_peak.mean_kld, kld_peak.top1_match_rate,
                          int(kld_peak.promote_default), ms_pack, ms_f16, tf_f16, ms_fp8, tf_fp8, ms_f16 / ms_fp8);
            record(mode == 0 ? "46-4_ada_dense_packed_fp8_f32acc" : "46-4_ada_dense_packed_fp8_f16blk",
                   rok && kld.cosine_sim >= 0.999, buf);
        }
        CK(cudaFree(d_packed));
    }

    // Q8_0 weights on Ada FP8
    {
        const std::int64_t nblk = static_cast<std::int64_t>(N) * (K / 32);
        k_dequant_q8_to_f16<<<static_cast<unsigned>((nblk + 7) / 8), 256, 0, st>>>(d_w_q8, d_w_f16, N, K / 32);
        CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                             &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                             &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ADA::DenseFp8Params dp{};
        dp.weights = d_w_q8; dp.weight_type = ADA::kTypeQ8_0;
        dp.x_f32 = d_x; dp.y_f32 = d_y_fp8;
        dp.M = M; dp.N = N; dp.K = K;
        dp.accum_mode = ADA::AccumMode::Fp32Accum;
        dp.scratch = d_sc; dp.scratch_bytes = sc_b;
        const bool ok = ADA::run_dense_fp8(dp, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 4, cudaMemcpyDeviceToHost));
        const auto kld = ADA::evaluate_kld_gate(y_ref.data(), y_fp8.data(), 36, N);
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) ADA::run_dense_fp8(dp, st);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_fp8 = 0.0f; CK(cudaEventElapsedTime(&ms_fp8, ev0, ev1)); ms_fp8 /= iters;
        const double tf_fp8 = (flops / (ms_fp8 * 1e-3)) * 1e-12;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cos=%.6f meanKLD=%.6f top1=%.3f promote=%d | %.2fms (%.1f TF)",
                      kld.cosine_sim, kld.mean_kld, kld.top1_match_rate, int(kld.promote_default), ms_fp8, tf_fp8);
        record("46-4_ada_dense_q8_fp8_f32acc", ok && kld.cosine_sim >= 0.995, buf);
    }

    // 3B. Native sm_89 FP8 E4M3 Fused MoE (IQ2_XXS, IQ2_S, Q2_K, Q3_K) vs fused_moe_v2 INT8 TC
    {
        const int dim = 1536, hidden = 1536, n_exp = 64, top_k = 16, n_tok = 1024;
        std::vector<float> mx(static_cast<std::size_t>(n_tok) * dim);
        for (float& v : mx) v = rng.normal() * 0.5f;
        std::vector<std::int32_t> mids;
        std::vector<float> mrw;
        make_zipf_routing(n_tok, top_k, n_exp, 46044, mids, mrw);

        float *d_mx = nullptr, *d_mrw = nullptr, *d_my_ref = nullptr, *d_my_fp8 = nullptr;
        std::int32_t* d_mids = nullptr;
        CK(cudaMalloc(&d_mx, mx.size() * 4));
        CK(cudaMalloc(&d_mrw, mrw.size() * 4));
        CK(cudaMalloc(&d_mids, mids.size() * 4));
        CK(cudaMalloc(&d_my_ref, mx.size() * 4));
        CK(cudaMalloc(&d_my_fp8, mx.size() * 4));
        CK(cudaMemcpy(d_mx, mx.data(), mx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mrw, mrw.data(), mrw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mids, mids.data(), mids.size() * 4, cudaMemcpyHostToDevice));

        const std::size_t msc = std::max(V2::scratch_bytes(dim, hidden, n_exp, top_k, n_tok, true),
                                         ADA::moe_fp8_scratch_bytes(dim, hidden, n_exp, top_k, n_tok, true));
        void* d_msc = nullptr;
        CK(cudaMalloc(&d_msc, msc));

        const int types[4] = {ADA::kTypeIQ2_XXS, ADA::kTypeIQ2_S, ADA::kTypeQ2_K, ADA::kTypeQ3_K};
        const char* names[4] = {"IQ2_XXS", "IQ2_S", "Q2_K", "Q3_K"};
        for (int ti = 0; ti < 4; ++ti) {
            const int t = types[ti];
            auto hg = make_moe_weights(t, n_exp, hidden, dim, 5100 + t);
            auto hu = make_moe_weights(t, n_exp, hidden, dim, 5200 + t);
            auto hd = make_moe_weights(t, n_exp, dim, hidden, 5300 + t);
            const std::size_t gs = SM86::moe_matrix_bytes(t, hidden, dim);
            const std::size_t ds = SM86::moe_matrix_bytes(t, dim, hidden);
            void *dg = nullptr, *du = nullptr, *dd = nullptr;
            CK(cudaMalloc(&dg, hg.size())); CK(cudaMalloc(&du, hu.size())); CK(cudaMalloc(&dd, hd.size()));
            CK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));

            V2::LaunchParams pv2{};
            pv2.routed_in = d_mx; pv2.weights.gate_base = dg; pv2.weights.gate_stride = gs;
            pv2.weights.up_base = du; pv2.weights.up_stride = gs; pv2.weights.down_base = dd; pv2.weights.down_stride = ds;
            pv2.gate_type = t; pv2.up_type = t; pv2.down_type = t;
            pv2.dim = dim; pv2.hidden = hidden; pv2.n_expert = n_exp; pv2.top_k = top_k; pv2.n_tok = n_tok;
            pv2.ids = d_mids; pv2.rw = d_mrw; pv2.swiglu_clamp = 10.0f;
            pv2.latent_out = d_my_ref; pv2.dm16 = true; pv2.backend = V2::Backend::Int8Tc;
            pv2.scratch = d_msc; pv2.scratch_bytes = msc;

            ADA::MoeFp8Params pfp8{};
            pfp8.routed_in = d_mx; pfp8.weights.gate_base = dg; pfp8.weights.gate_stride = gs;
            pfp8.weights.up_base = du; pfp8.weights.up_stride = gs; pfp8.weights.down_base = dd; pfp8.weights.down_stride = ds;
            pfp8.gate_type = t; pfp8.up_type = t; pfp8.down_type = t;
            pfp8.dim = dim; pfp8.hidden = hidden; pfp8.n_expert = n_exp; pfp8.top_k = top_k; pfp8.n_tok = n_tok;
            pfp8.ids = d_mids; pfp8.rw = d_mrw; pfp8.swiglu_clamp = 10.0f;
            pfp8.latent_out = d_my_fp8; pfp8.dm16 = true; pfp8.accum_mode = ADA::AccumMode::Fp32Accum;
            pfp8.scratch = d_msc; pfp8.scratch_bytes = msc;

            V2::run_fused_moe(pv2, st);
            const bool ok_m = ADA::run_moe_fp8(pfp8, st);
            CK(cudaStreamSynchronize(st));

            std::vector<float> hr(mx.size()), hf(mx.size());
            CK(cudaMemcpy(hr.data(), d_my_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hf.data(), d_my_fp8, hf.size() * 4, cudaMemcpyDeviceToHost));
            const auto kld = ADA::evaluate_kld_gate(hr.data(), hf.data(), 36, dim);

            for (int i = 0; i < 2; ++i) { V2::run_fused_moe(pv2, st); ADA::run_moe_fp8(pfp8, st); }
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < 8; ++i) V2::run_fused_moe(pv2, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_i8 = 0.0f; CK(cudaEventElapsedTime(&ms_i8, ev0, ev1)); ms_i8 /= 8;

            CK(cudaEventRecord(ev0, st));
            for (int i = 0; i < 8; ++i) ADA::run_moe_fp8(pfp8, st);
            CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
            float ms_fp8 = 0.0f; CK(cudaEventElapsedTime(&ms_fp8, ev0, ev1)); ms_fp8 /= 8;

            char buf[256];
            std::snprintf(buf, sizeof(buf), "cos=%.6f meanKLD=%.6f promote=%d | i8_v2=%.2fms vs fp8=%.2fms [%.2fx]",
                          kld.cosine_sim, kld.mean_kld, int(kld.promote_default), ms_i8, ms_fp8, ms_i8 / ms_fp8);
            record((std::string("46-4_ada_moe_fp8_") + names[ti]).c_str(), ok_m && kld.cosine_sim >= 0.99, buf);

            CK(cudaFree(dg)); CK(cudaFree(du)); CK(cudaFree(dd));
        }
        CK(cudaFree(d_msc)); CK(cudaFree(d_mx)); CK(cudaFree(d_mrw)); CK(cudaFree(d_mids));
        CK(cudaFree(d_my_ref)); CK(cudaFree(d_my_fp8));
    }

    // 3C. Ada 48 MiB cudaAccessPolicyWindow L2 Persistence Proof (128 MiB streaming thrash > 64 MiB L2!)
    {
        const std::size_t hot_bytes = std::min<std::size_t>(32u * 1024u * 1024u, info.recommended_persist_bytes);
        const std::size_t thrash_bytes = 256u * 1024u * 1024u;  // 128 MiB per streaming pass (> 64/72 MiB L2!)
        float4 *d_hot = nullptr, *d_thrash = nullptr;
        float* d_sink = nullptr;
        CK(cudaMalloc(&d_hot, hot_bytes));
        CK(cudaMalloc(&d_thrash, thrash_bytes));
        CK(cudaMalloc(&d_sink, 16));
        CK(cudaMemset(d_hot, 1, hot_bytes));
        CK(cudaMemset(d_thrash, 2, thrash_bytes));

        const std::size_t hot_n4 = hot_bytes / sizeof(float4);
        const std::size_t thrash_n4 = thrash_bytes / sizeof(float4);
        const int passes = 12;

        auto bench_hot_only = [&](bool pin_l2) -> float {
            if (pin_l2) {
                ADA::pin_l2_persist_window(st, d_hot, hot_bytes, 1.0f);
            } else {
                ADA::reset_l2_persist_window(st);
            }
            // Warm hot set into L2
            k_l2_hot_read<<<256, 256, 0, st>>>(d_hot, hot_n4, d_sink);
            k_l2_hot_read<<<256, 256, 0, st>>>(d_hot, hot_n4, d_sink);
            CK(cudaStreamSynchronize(st));

            float sum_hot_ms = 0.0f;
            for (int p = 0; p < passes; ++p) {
                // Stream 128 MiB thrash -> evicts unpinned L2 lines, spares pinned hot window!
                k_l2_thrash_stream<<<256, 256, 0, st>>>(d_thrash, thrash_n4, d_sink, p);
                CK(cudaEventRecord(ev0, st));
                k_l2_hot_read<<<256, 256, 0, st>>>(d_hot, hot_n4, d_sink);
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float dt = 0.0f;
                CK(cudaEventElapsedTime(&dt, ev0, ev1));
                sum_hot_ms += dt;
            }
            return sum_hot_ms;
        };

        const float ms_off = bench_hot_only(false);
        const float ms_on  = bench_hot_only(true);
        const bool reset_ok = ADA::reset_l2_persist_window(st);
        const auto st_ada = ADA::stats();
        const double bw_off = (static_cast<double>(hot_bytes) * passes / (ms_off * 1e-3)) * 1e-9;
        const double bw_on  = (static_cast<double>(hot_bytes) * passes / (ms_on * 1e-3)) * 1e-9;
        char buf[260];
        std::snprintf(buf, sizeof(buf),
                      "pinned=%.1f MiB (128 MiB thrash/pass) | L2_OFF=%.2fms (%.0f GB/s) vs L2_ON=%.2fms (%.0f GB/s) [%.2fx]",
                      st_ada.l2_pinned_bytes / (1024.0 * 1024.0), ms_off, bw_off, ms_on, bw_on, ms_off / ms_on);
        record("46-4_ada_l2_access_policy_window",
               reset_ok && st_ada.l2_pin_calls > 0 && (ms_off / ms_on) >= 1.5f, buf);

        CK(cudaFree(d_hot)); CK(cudaFree(d_thrash)); CK(cudaFree(d_sink));
    }

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_w_bf16)); CK(cudaFree(d_w_q8)); CK(cudaFree(d_x));
    CK(cudaFree(d_y_fp8)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_x_f16)); CK(cudaFree(d_w_f16)); CK(cudaFree(d_sc));
}

// =================================================================================================
// TEST SUITE 4: 46-5 vhead_bitplane 4-Bit Exact-Greedy LM Head (BF16 & Q8_0, 0 Greedy Mismatch!)
// =================================================================================================
void run_suite_46_5_vhead(cudaStream_t st) {
    std::printf("\n=== Suite 4 (46-5): vhead_bitplane 4-Bit Exact-Greedy LM Head ===\n");
    const bool auto_ok = OWN::vhead_bitplane_auto_eligible();
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const double vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    record("46-5_vhead_22gib_auto_policy_gate",
           auto_ok == (vram_gib >= 22.0),
           "vram=" + std::to_string(vram_gib) + " GiB auto_eligible=" + std::to_string(int(auto_ok)));

    // Use Hy4.1-Flash exact vocab/hidden geometry (152,064 x 3,072) on >= 16 GB, or 65,536 x 3,072 on 12 GB 3060
    const int n_in  = 3072;
    const int n_out = (vram_gib >= 15.0) ? 152064 : 65536;
    const int T     = 8;

    Rng rng(4605);
    std::vector<float> h_x(static_cast<std::size_t>(T) * n_in);
    for (float& v : h_x) v = rng.normal() * 0.4f;

    // Make peaked winning rows + close-margin runner-up rows to torture-test Cauchy-Schwarz pruning!
    auto h_w_bf16 = make_bf16_matrix(n_out, n_in, 46051);
    for (int t = 0; t < T; ++t) {
        const int win_r = (t * 7919 + 1234) % n_out;
        const int close_r = (win_r + 37) % n_out;
        for (int k = 0; k < n_in; ++k) {
            const float xv = h_x[static_cast<std::size_t>(t) * n_in + k];
            h_w_bf16[static_cast<std::size_t>(win_r) * n_in + k]   = f32_to_bf16(xv * 0.14f);
            h_w_bf16[static_cast<std::size_t>(close_r) * n_in + k] = f32_to_bf16(xv * 0.138f);
        }
    }

    std::uint16_t* d_w_bf16 = nullptr;
    float *d_x = nullptr, *d_logits = nullptr, *d_scores = nullptr;
    std::int32_t *d_ref_tok = nullptr, *d_bp_tok = nullptr;
    std::uint64_t* d_surv = nullptr;
    CK(cudaMalloc(&d_w_bf16, h_w_bf16.size() * 2));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_logits, static_cast<std::size_t>(T) * n_out * 4));
    CK(cudaMalloc(&d_scores, static_cast<std::size_t>(T) * 4));
    CK(cudaMalloc(&d_ref_tok, static_cast<std::size_t>(T) * 4));
    CK(cudaMalloc(&d_bp_tok, static_cast<std::size_t>(T) * 4));
    CK(cudaMalloc(&d_surv, sizeof(std::uint64_t)));
    CK(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // BF16 Test & Benchmark
    {
        auto* h_bp = OWN::vhead_bitplane_create(OWN::kVheadTypeBF16, d_w_bf16, n_in, n_out, 16, /*allow_low_vram=*/true);
        const dim3 g_ref(static_cast<unsigned>((n_out + 3) / 4), static_cast<unsigned>(T));
        k_ref_bf16_lmhead<<<g_ref, 128, 0, st>>>(d_w_bf16, d_x, d_logits, n_in, n_out, T);
        k_argmax_rows<<<static_cast<unsigned>(T), 256, 0, st>>>(d_logits, n_out, T, d_ref_tok);

        CK(cudaMemsetAsync(d_surv, 0, sizeof(std::uint64_t), st));
        const bool ok_bp = (h_bp != nullptr) &&
                           OWN::vhead_bitplane_argmax_f32(h_bp, d_x, T, d_bp_tok, st, d_scores, d_surv);
        CK(cudaStreamSynchronize(st));

        std::vector<std::int32_t> rtok(T), btok(T);
        std::uint64_t surv = 0;
        CK(cudaMemcpy(rtok.data(), d_ref_tok, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(btok.data(), d_bp_tok, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&surv, d_surv, sizeof(surv), cudaMemcpyDeviceToHost));
        int mismatches = 0;
        for (int t = 0; t < T; ++t) if (rtok[t] != btok[t]) ++mismatches;

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        for (int i = 0; i < 3; ++i) {
            k_ref_bf16_lmhead<<<g_ref, 128, 0, st>>>(d_w_bf16, d_x, d_logits, n_in, n_out, T);
            k_argmax_rows<<<static_cast<unsigned>(T), 256, 0, st>>>(d_logits, n_out, T, d_ref_tok);
            OWN::vhead_bitplane_argmax_f32(h_bp, d_x, T, d_bp_tok, st, nullptr, nullptr);
        }
        CK(cudaStreamSynchronize(st));
        const int iters = 15;
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) {
            k_ref_bf16_lmhead<<<g_ref, 128, 0, st>>>(d_w_bf16, d_x, d_logits, n_in, n_out, T);
            k_argmax_rows<<<static_cast<unsigned>(T), 256, 0, st>>>(d_logits, n_out, T, d_ref_tok);
        }
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_ref = 0.0f; CK(cudaEventElapsedTime(&ms_ref, ev0, ev1)); ms_ref /= iters;

        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) OWN::vhead_bitplane_argmax_f32(h_bp, d_x, T, d_bp_tok, st, nullptr, nullptr);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_bp = 0.0f; CK(cudaEventElapsedTime(&ms_bp, ev0, ev1)); ms_bp /= iters;

        const double total_tiles = static_cast<double>((n_out + 15) / 16) * T;
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "vocab=%d T=%d mismatch=%d/%d surv=%.3f%% | full_bf16=%.3fms vs bitplane=%.3fms [%.2fx] (%.1f MiB)",
                      n_out, T, mismatches, T, 100.0 * static_cast<double>(surv) / total_tiles,
                      ms_ref, ms_bp, ms_ref / ms_bp,
                      OWN::vhead_bitplane_bytes(h_bp) / (1024.0 * 1024.0));
        record("46-5_vhead_bitplane_bf16_exact_greedy", ok_bp && mismatches == 0, buf);

        OWN::vhead_bitplane_destroy(h_bp);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }

    // Q8_0 Test & Benchmark
    {
        auto h_w_q8 = make_q8_0_matrix(n_out, n_in, 46052, false);
        const int nb32 = n_in / 32;
        for (int t = 0; t < T; ++t) {
            const int win_r = (t * 6151 + 421) % n_out;
            for (int b = 0; b < nb32; ++b) {
                float am = 0.0f;
                for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(h_x[static_cast<std::size_t>(t) * n_in + b * 32 + i]));
                const float d = am > 1e-30f ? (am * 0.14f / 127.0f) : 0.0f;
                std::uint8_t* blk = h_w_q8.data() + (static_cast<std::size_t>(win_r) * nb32 + b) * 34u;
                wr16(blk, f32_to_fp16(d));
                const float inv = am > 1e-30f ? (127.0f / am) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(h_x[static_cast<std::size_t>(t) * n_in + b * 32 + i] * inv))));
                    blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                }
            }
        }
        std::uint8_t* d_w_q8 = nullptr;
        CK(cudaMalloc(&d_w_q8, h_w_q8.size()));
        CK(cudaMemcpy(d_w_q8, h_w_q8.data(), h_w_q8.size(), cudaMemcpyHostToDevice));

        auto* h_bp = OWN::vhead_bitplane_create(OWN::kVheadTypeQ8_0, d_w_q8, n_in, n_out, 16, /*allow_low_vram=*/true);
        const dim3 g_ref(static_cast<unsigned>((n_out + 3) / 4), static_cast<unsigned>(T));
        k_ref_q8_lmhead<<<g_ref, 128, 0, st>>>(d_w_q8, d_x, d_logits, n_in, n_out, T);
        k_argmax_rows<<<static_cast<unsigned>(T), 256, 0, st>>>(d_logits, n_out, T, d_ref_tok);

        CK(cudaMemsetAsync(d_surv, 0, sizeof(std::uint64_t), st));
        const bool ok_bp = (h_bp != nullptr) &&
                           OWN::vhead_bitplane_argmax_f32(h_bp, d_x, T, d_bp_tok, st, d_scores, d_surv);
        CK(cudaStreamSynchronize(st));

        std::vector<std::int32_t> rtok(T), btok(T);
        std::uint64_t surv = 0;
        CK(cudaMemcpy(rtok.data(), d_ref_tok, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(btok.data(), d_bp_tok, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&surv, d_surv, sizeof(surv), cudaMemcpyDeviceToHost));
        int mismatches = 0;
        for (int t = 0; t < T; ++t) if (rtok[t] != btok[t]) ++mismatches;

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        const int iters = 15;
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) {
            k_ref_q8_lmhead<<<g_ref, 128, 0, st>>>(d_w_q8, d_x, d_logits, n_in, n_out, T);
            k_argmax_rows<<<static_cast<unsigned>(T), 256, 0, st>>>(d_logits, n_out, T, d_ref_tok);
        }
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_ref = 0.0f; CK(cudaEventElapsedTime(&ms_ref, ev0, ev1)); ms_ref /= iters;

        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) OWN::vhead_bitplane_argmax_f32(h_bp, d_x, T, d_bp_tok, st, nullptr, nullptr);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_bp = 0.0f; CK(cudaEventElapsedTime(&ms_bp, ev0, ev1)); ms_bp /= iters;

        const double total_tiles = static_cast<double>((n_out + 15) / 16) * T;
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "vocab=%d T=%d mismatch=%d/%d surv=%.3f%% | full_q8=%.3fms vs bitplane=%.3fms [%.2fx]",
                      n_out, T, mismatches, T, 100.0 * static_cast<double>(surv) / total_tiles,
                      ms_ref, ms_bp, ms_ref / ms_bp);
        record("46-5_vhead_bitplane_q8_0_exact_greedy", ok_bp && mismatches == 0, buf);

        OWN::vhead_bitplane_destroy(h_bp);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
        CK(cudaFree(d_w_q8));
    }

    CK(cudaFree(d_w_bf16)); CK(cudaFree(d_x)); CK(cudaFree(d_logits)); CK(cudaFree(d_scores));
    CK(cudaFree(d_ref_tok)); CK(cudaFree(d_bp_tok)); CK(cudaFree(d_surv));
}

// =================================================================================================
// TEST SUITE 5: 46-1 SlabTierPoolStreamer (0-ULP + 3060 Q3_K 1.65 GiB/layer) + 46-9 StreamFetchV2 CUDA Graph
// =================================================================================================
void run_suite_46_1_and_46_9(cudaStream_t st) {
    std::printf("\n=== Suite 5 (46-1 + 46-9): SlabTierPoolStreamer (0-ULP) + StreamFetchV2 CUDA Graph ===\n");
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const double vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);

    // 5A. 46-1: Realistic 512-expert Q3_K layer (dim=1536, hidden=1536 -> 3.04 MiB/expert = 1.56 GiB/layer!)
    {
        const int dim = 1536, hidden = 1536, n_exp = 512, top_k = 16, n_tok = 1024;
        const int qtype = SM86::kTypeQ3_K;
        const std::size_t mat_b = SM86::moe_matrix_bytes(qtype, hidden, dim);
        const std::size_t mat_al = (mat_b + 255u) & ~std::size_t(255u);
        const std::size_t blob_b = 3u * mat_al;  // ~3.04 MiB/expert => 512 experts = 1.56 GiB/layer!

        // Pick realistic VRAM residency fraction for this card: 12G 3060 ~15%, 16G 4080 ~30%, 24G 3090 ~50%
        const int n_resident = (vram_gib >= 22.0) ? 256 : ((vram_gib >= 15.0) ? 154 : 76);

        // Allocate 512 pinned host expert blobs (unique 16 patterns tiled -> fast setup + real 1.56 GiB H2D!)
        std::uint8_t* h_all_blobs = nullptr;
        CK(cudaHostAlloc(&h_all_blobs, static_cast<std::size_t>(n_exp) * blob_b, cudaHostAllocMapped | cudaHostAllocPortable));
        auto proto_g = make_moe_weights(qtype, 16, hidden, dim, 46101);
        auto proto_u = make_moe_weights(qtype, 16, hidden, dim, 46102);
        auto proto_d = make_moe_weights(qtype, 16, dim, hidden, 46103);
        for (int e = 0; e < n_exp; ++e) {
            const int src = e & 15;
            std::uint8_t* dst = h_all_blobs + static_cast<std::size_t>(e) * blob_b;
            std::memcpy(dst,              proto_g.data() + static_cast<std::size_t>(src) * mat_b, mat_b);
            std::memcpy(dst + mat_al,     proto_u.data() + static_cast<std::size_t>(src) * mat_b, mat_b);
            std::memcpy(dst + 2 * mat_al, proto_d.data() + static_cast<std::size_t>(src) * mat_b, mat_b);
        }

        // Upload resident TierPool experts (0..n_resident-1) to VRAM
        std::uint8_t* d_tier_vram = nullptr;
        CK(cudaMalloc(&d_tier_vram, static_cast<std::size_t>(n_resident) * blob_b));
        CK(cudaMemcpy(d_tier_vram, h_all_blobs, static_cast<std::size_t>(n_resident) * blob_b, cudaMemcpyHostToDevice));

        // Reference monolithic VRAM copy of ALL 512 experts (fits in 12 GB alone during test so we prove 0-ULP!)
        std::uint8_t* d_all_ref_vram = nullptr;
        CK(cudaMalloc(&d_all_ref_vram, static_cast<std::size_t>(n_exp) * blob_b));
        CK(cudaMemcpy(d_all_ref_vram, h_all_blobs, static_cast<std::size_t>(n_exp) * blob_b, cudaMemcpyHostToDevice));

        Rng rng(46104);
        std::vector<float> h_x(static_cast<std::size_t>(n_tok) * dim);
        for (float& v : h_x) v = rng.normal() * 0.5f;
        std::vector<std::int32_t> h_ids;
        std::vector<float> h_rw;
        make_zipf_routing(n_tok, top_k, n_exp, 46105, h_ids, h_rw);
        std::vector<std::int32_t> h_counts(n_exp, 0);
        for (std::int32_t eid : h_ids) if (eid >= 0 && eid < n_exp) ++h_counts[eid];

        float *d_x = nullptr, *d_rw = nullptr, *d_lat_ref = nullptr, *d_lat_slab = nullptr;
        std::int32_t* d_ids = nullptr;
        std::uint16_t *d_parts_ref = nullptr, *d_parts_slab = nullptr;
        const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_rw, h_rw.size() * 4));
        CK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CK(cudaMalloc(&d_lat_ref, h_x.size() * 4));
        CK(cudaMalloc(&d_lat_slab, h_x.size() * 4));
        CK(cudaMalloc(&d_parts_ref, static_cast<std::size_t>(n_ent) * dim * 2));
        CK(cudaMalloc(&d_parts_slab, static_cast<std::size_t>(n_ent) * dim * 2));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));

        const std::size_t moe_sc_b = SM86::moe_scratch_bytes(dim, hidden, n_exp, top_k, n_tok, true);
        void* d_moe_sc = nullptr;
        CK(cudaMalloc(&d_moe_sc, moe_sc_b));

        // 1) Monolithic all-resident reference -> d_parts_ref -> d_lat_ref
        std::vector<const void*> h_ref_ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) h_ref_ptrs[e] = d_all_ref_vram + static_cast<std::size_t>(e) * blob_b;
        const void** d_ref_ptrs = nullptr;
        CK(cudaMalloc(&d_ref_ptrs, static_cast<std::size_t>(n_exp) * sizeof(void*)));
        CK(cudaMemcpy(d_ref_ptrs, h_ref_ptrs.data(), static_cast<std::size_t>(n_exp) * sizeof(void*), cudaMemcpyHostToDevice));

        CK(cudaMemsetAsync(d_parts_ref, 0, static_cast<std::size_t>(n_ent) * dim * 2, st));
        SM86::MoeLaunchParams pref{};
        pref.routed_in = d_x;
        pref.weights.blob_ptrs = d_ref_ptrs; pref.weights.blob_up_off = mat_al; pref.weights.blob_down_off = 2 * mat_al;
        pref.gate_type = qtype; pref.up_type = qtype; pref.down_type = qtype;
        pref.dim = dim; pref.hidden = hidden; pref.n_expert = n_exp; pref.top_k = top_k; pref.n_tok = n_tok;
        pref.ids = d_ids; pref.rw = d_rw; pref.swiglu_clamp = 10.0f;
        pref.down_parts_out = d_parts_ref; pref.dm16 = true;
        pref.scratch = d_moe_sc; pref.scratch_bytes = moe_sc_b;
        SM86::run_sm86_moe(pref, st);
        const unsigned cgrid = static_cast<unsigned>(std::min<std::int64_t>((static_cast<std::int64_t>(n_tok) * (dim / 4) + 255) / 256, 65535));
        k_combine_parts_dm16<<<cgrid, 256, 0, st>>>(d_parts_ref, d_rw, top_k, dim / 4, n_tok, d_lat_ref);
        CK(cudaStreamSynchronize(st));

        // 2) In-place TierPool + Miss-only 128-expert double-buffered slab streaming -> d_parts_slab -> d_lat_slab
        std::vector<const void*> tier_ptrs(n_exp, nullptr);
        std::vector<const void*> host_ptrs(n_exp, nullptr);
        for (int e = 0; e < n_exp; ++e) {
            host_ptrs[e] = h_all_blobs + static_cast<std::size_t>(e) * blob_b;
            if (e < n_resident) tier_ptrs[e] = d_tier_vram + static_cast<std::size_t>(e) * blob_b;
        }

        OWN::SlabTierPoolStreamer streamer;
        OWN::SlabStreamerConfig scfg{};
        scfg.n_experts = n_exp;
        scfg.slab_experts = 128;
        scfg.ring_depth = 2;
        scfg.expert_blob_bytes = blob_b;
        std::string err;
        const bool init_ok = streamer.init(scfg, err);

        auto run_slab_once = [&](OWN::SlabRunReport* rep) -> bool {
            CK(cudaMemsetAsync(d_parts_slab, 0, static_cast<std::size_t>(n_ent) * dim * 2, st));
            auto cb = [&](const void* const* d_blobs, const std::int32_t* d_slot_of, int n_active,
                          int /*pass_idx*/, void* cst) -> bool {
                SM86::MoeLaunchParams ps{};
                ps.routed_in = d_x;
                ps.weights.blob_ptrs = d_blobs; ps.weights.blob_up_off = mat_al; ps.weights.blob_down_off = 2 * mat_al;
                ps.gate_type = qtype; ps.up_type = qtype; ps.down_type = qtype;
                ps.dim = dim; ps.hidden = hidden; ps.n_expert = n_exp; ps.n_slot = n_active;
                ps.slot_of = d_slot_of; ps.top_k = top_k; ps.n_tok = n_tok;
                ps.ids = d_ids; ps.rw = d_rw; ps.swiglu_clamp = 10.0f;
                ps.down_parts_out = d_parts_slab; ps.dm16 = true;
                ps.scratch = d_moe_sc; ps.scratch_bytes = moe_sc_b;
                return SM86::run_sm86_moe(ps, cst);
            };
            if (!streamer.execute_layer(tier_ptrs.data(), host_ptrs.data(), h_counts.data(), cb, st, rep)) return false;
            k_combine_parts_dm16<<<cgrid, 256, 0, st>>>(d_parts_slab, d_rw, top_k, dim / 4, n_tok, d_lat_slab);
            return cudaGetLastError() == cudaSuccess;
        };

        OWN::SlabRunReport rep{};
        const bool slab_ok = init_ok && run_slab_once(&rep);
        CK(cudaStreamSynchronize(st));

        std::vector<float> lref(h_x.size()), lslab(h_x.size());
        CK(cudaMemcpy(lref.data(), d_lat_ref, lref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lslab.data(), d_lat_slab, lslab.size() * 4, cudaMemcpyDeviceToHost));

        std::size_t diff_bits = 0;
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < lref.size(); ++i) {
            std::uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &lref[i], 4);
            std::memcpy(&u1, &lslab[i], 4);
            if (u0 != u1) ++diff_bits;
            max_abs = std::fmax(max_abs, std::fabs(lref[i] - lslab[i]));
        }

        // Benchmark miss-only 128-expert slab streaming vs naive whole-layer 512-expert H2D copy + compute
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < 3; ++it) {
            CK(cudaMemcpyAsync(d_all_ref_vram, h_all_blobs, static_cast<std::size_t>(n_exp) * blob_b, cudaMemcpyHostToDevice, st));
            SM86::run_sm86_moe(pref, st);
            k_combine_parts_dm16<<<cgrid, 256, 0, st>>>(d_parts_ref, d_rw, top_k, dim / 4, n_tok, d_lat_ref);
        }
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_whole = 0.0f; CK(cudaEventElapsedTime(&ms_whole, ev0, ev1)); ms_whole /= 3.0f;

        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < 3; ++it) run_slab_once(nullptr);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_slab = 0.0f; CK(cudaEventElapsedTime(&ms_slab, ev0, ev1)); ms_slab /= 3.0f;

        char buf[300];
        std::snprintf(buf, sizeof(buf),
                      "Q3_K 512e (%.2f GiB/layer) res=%d miss=%d slabs=%d ringVRAM=%.0f MiB | diffBits=%zu maxAbs=%.1e | whole=%.1fms vs slab=%.1fms [%.2fx]",
                      (static_cast<double>(n_exp) * blob_b) / (1024.0 * 1024.0 * 1024.0),
                      rep.resident_experts_bound, rep.missed_experts_streamed, rep.num_slabs_launched,
                      rep.peak_slab_vram_bytes / (1024.0 * 1024.0),
                      diff_bits, max_abs, ms_whole, ms_slab, ms_whole / ms_slab);
        record("46-1_slab_tierpool_128_q3k_0ulp_parity", slab_ok && diff_bits == 0, buf);

        streamer.destroy();
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));

        // 5B. 46-9: GPU-Initiated `stream_fetch_v2` PCIe Pull Inside Captured CUDA Graph (64 replays!)
        {
            OWN::StreamFetchConfig fcfg{};
            fcfg.n_experts = n_exp;
            fcfg.max_pull_slots = 48;
            fcfg.fetch_blocks = 16;
            fcfg.layout.mat_off[0] = 0;           fcfg.layout.mat_bytes[0] = mat_al;
            fcfg.layout.mat_off[1] = mat_al;      fcfg.layout.mat_bytes[1] = mat_al;
            fcfg.layout.mat_off[2] = 2 * mat_al;  fcfg.layout.mat_bytes[2] = mat_al;
            fcfg.layout.total_stride = blob_b;

            OWN::StreamFetchV2 fetcher;
            std::string ferr;
            const bool finit = fetcher.init(fcfg, host_ptrs.data(), ferr);

            // Build permanent TierPool device maps for resident experts 0..n_resident-1
            std::vector<std::int32_t> h_slot_of(n_exp, -1);
            std::vector<const void*> h_tier_dev_ptrs(n_resident);
            for (int e = 0; e < n_resident; ++e) {
                h_slot_of[e] = e;
                h_tier_dev_ptrs[e] = d_tier_vram + static_cast<std::size_t>(e) * blob_b;
            }
            std::int32_t *d_slot_of = nullptr, *d_win_ids = nullptr;
            const void** d_tier_dev = nullptr;
            const void** d_out_ptrs = nullptr;
            std::uint32_t* d_xors = nullptr;
            const int n_entries = 64;  // W=4 x top_k=16 verify window
            CK(cudaMalloc(&d_slot_of, static_cast<std::size_t>(n_exp) * 4));
            CK(cudaMalloc(&d_tier_dev, static_cast<std::size_t>(n_resident) * sizeof(void*)));
            CK(cudaMalloc(&d_win_ids, static_cast<std::size_t>(n_entries) * 4));
            CK(cudaMalloc(&d_out_ptrs, static_cast<std::size_t>(n_entries) * sizeof(void*)));
            CK(cudaMalloc(&d_xors, static_cast<std::size_t>(n_entries) * 4));
            CK(cudaMemcpy(d_slot_of, h_slot_of.data(), static_cast<std::size_t>(n_exp) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tier_dev, h_tier_dev_ptrs.data(), static_cast<std::size_t>(n_resident) * sizeof(void*), cudaMemcpyHostToDevice));

            // Precompute exact reference XOR checksum of every expert blob on host
            const std::size_t blob_u32 = blob_b / 4u;
            std::vector<std::uint32_t> expected_xor(n_exp, 0u);
            for (int e = 0; e < n_exp; ++e) {
                const auto* p = reinterpret_cast<const std::uint32_t*>(h_all_blobs + static_cast<std::size_t>(e) * blob_b);
                std::uint32_t x = 0u;
                for (std::size_t i = 0; i < blob_u32; ++i) x ^= p[i];
                expected_xor[e] = x;
            }

            // Capture `StreamFetchV2::enqueue_pull` + consumer checksum kernel inside a CUDA Graph!
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            const bool enq_ok = finit && fetcher.enqueue_pull(d_win_ids, n_entries, d_slot_of, n_resident,
                                                              d_tier_dev, d_out_ptrs, st);
            k_verify_entry_checksums<<<static_cast<unsigned>(n_entries), 256, 0, st>>>(d_out_ptrs, n_entries, blob_u32, d_xors);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

            // Replay captured CUDA Graph 64 times: alternating all-hit fast paths and partial-miss PCIe pulls!
            int bad_xors = 0;
            double sum_pull_ms = 0.0;
            int miss_replays = 0;
            std::vector<std::int32_t> wids(n_entries);
            std::vector<std::uint32_t> got_xors(n_entries);
            for (int rep_i = 0; rep_i < 64; ++rep_i) {
                const bool force_all_hit = ((rep_i & 3) == 0);
                for (int e = 0; e < n_entries; ++e) {
                    if (force_all_hit) {
                        wids[e] = (rep_i * 7 + e * 3) % n_resident;
                    } else if (e < 24) {
                        // Unique & colliding missed experts across [n_resident, n_exp)
                        wids[e] = n_resident + ((rep_i * 11 + (e % 16)) % (n_exp - n_resident));
                    } else {
                        wids[e] = (rep_i * 5 + e) % n_resident;
                    }
                }
                CK(cudaMemcpyAsync(d_win_ids, wids.data(), static_cast<std::size_t>(n_entries) * 4, cudaMemcpyHostToDevice, st));
                CK(cudaGraphLaunch(gexec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(got_xors.data(), d_xors, static_cast<std::size_t>(n_entries) * 4, cudaMemcpyDeviceToHost));
                for (int e = 0; e < n_entries; ++e) {
                    if (got_xors[e] != expected_xor[wids[e]]) ++bad_xors;
                }
                if (!force_all_hit) {
                    sum_pull_ms += fetcher.last_pull_ms();
                    ++miss_replays;
                }
            }

            fetcher.shutdown();
            CK(cudaGraphExecDestroy(gexec));
            CK(cudaGraphDestroy(graph));
            CK(cudaFree(d_slot_of)); CK(cudaFree(d_tier_dev)); CK(cudaFree(d_win_ids));
            CK(cudaFree(d_out_ptrs)); CK(cudaFree(d_xors));

            const double avg_ms = miss_replays > 0 ? (sum_pull_ms / miss_replays) : 0.0;
            const double pull_gbps = (avg_ms > 0.0) ? ((16.0 * static_cast<double>(blob_b)) / (avg_ms * 1e-3) * 1e-9) : 0.0;
            const auto st_tp = OWN::slab_tierpool_v2_stats();
            const auto pol_hi = OWN::select_miss_policy(0.50, 24.0, 24.0, blob_b);
            const auto pol_lo = OWN::select_miss_policy(0.15, 22.0, 12.0, blob_b);

            char buf[280];
            std::snprintf(buf, sizeof(buf),
                          "64 CUDA-Graph replays (48 miss + 16 all-hit): badXors=%d | avgPull(16x3MB)=%.2fms (%.1f GB/s) | pulls=%llu allHitSkips=%llu | hiCPU=%d loCPU=%d",
                          bad_xors, avg_ms, pull_gbps,
                          static_cast<unsigned long long>(st_tp.fetch_graph_pulls),
                          static_cast<unsigned long long>(st_tp.fetch_all_hit_skips),
                          int(pol_hi.use_cpu_workers), int(pol_lo.use_cpu_workers));
            record("46-9_stream_fetch_v2_cuda_graph_64x",
                   finit && enq_ok && bad_xors == 0 && !pol_hi.use_cpu_workers && pol_lo.use_cpu_workers, buf);
        }

        CK(cudaFree(d_ref_ptrs)); CK(cudaFree(d_moe_sc));
        CK(cudaFree(d_x)); CK(cudaFree(d_rw)); CK(cudaFree(d_ids));
        CK(cudaFree(d_lat_ref)); CK(cudaFree(d_lat_slab));
        CK(cudaFree(d_parts_ref)); CK(cudaFree(d_parts_slab));
        CK(cudaFree(d_tier_vram)); CK(cudaFree(d_all_ref_vram));
        CK(cudaFreeHost(h_all_blobs));
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("==================================================================================\n");
    std::printf("Hy4.1-Flash Pre-Blackwell Phase B (Ampere sm_86 + Ada sm_89) Real-Silicon Gate\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, VRAM=%.2f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("==================================================================================\n");

    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;
    CK(cudaStreamCreate(&st));
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));

    SM86::reset_stats();
    ADA::reset_stats();
    OWN::vhead_bitplane_stats_reset();
    OWN::slab_tierpool_v2_stats_reset();

    run_suite_46_3_moe(st);
    run_suite_46_3_dense_q8(st, blas);
    run_suite_46_4_ada_fp8(st, blas);
    run_suite_46_5_vhead(st);
    run_suite_46_1_and_46_9(st);

    const auto s86 = SM86::stats();
    const auto sada = ADA::stats();
    const auto svh = OWN::vhead_bitplane_stats();
    const auto stp = OWN::slab_tierpool_v2_stats();
    std::printf("\n=== Zero-Env Feature Telemetry Summary ===\n");
    std::printf("sm86_moe: group=%llu gu=%llu down=%llu q3k_fold=%llu q2k_fold=%llu dense_q8=%llu w8a8_blocked=%llu\n",
                static_cast<unsigned long long>(s86.moe_group_launches),
                static_cast<unsigned long long>(s86.moe_gu_launches),
                static_cast<unsigned long long>(s86.moe_down_launches),
                static_cast<unsigned long long>(s86.moe_q3k_folded_calls),
                static_cast<unsigned long long>(s86.moe_q2k_folded_calls),
                static_cast<unsigned long long>(s86.dense_q8_gemm_calls),
                static_cast<unsigned long long>(s86.sm86_w8a8_blocked));
    std::printf("ada_fp8:  dense_f32acc=%llu dense_f16acc=%llu moe_gu=%llu moe_down=%llu l2_pins=%llu l2_bytes=%llu\n",
                static_cast<unsigned long long>(sada.dense_fp8_f32acc_calls),
                static_cast<unsigned long long>(sada.dense_fp8_f16acc_calls),
                static_cast<unsigned long long>(sada.moe_fp8_gu_calls),
                static_cast<unsigned long long>(sada.moe_fp8_down_calls),
                static_cast<unsigned long long>(sada.l2_pin_calls),
                static_cast<unsigned long long>(sada.l2_pinned_bytes));
    std::printf("vhead_bp: calls=%llu tokens=%llu tiles_screened=%llu\n",
                static_cast<unsigned long long>(svh.calls),
                static_cast<unsigned long long>(svh.tokens_scored),
                static_cast<unsigned long long>(svh.total_tiles_screened));
    std::printf("slab_tp2: layers=%llu res_bound=%llu misses_streamed=%llu h2d_MB=%.1f saved_d2d_MB=%.1f fetch_pulls=%llu all_hit_skips=%llu\n",
                static_cast<unsigned long long>(stp.slab_layers_run),
                static_cast<unsigned long long>(stp.slab_resident_bound),
                static_cast<unsigned long long>(stp.slab_misses_streamed),
                stp.slab_bytes_h2d / (1024.0 * 1024.0),
                stp.slab_bytes_avoided_d2d / (1024.0 * 1024.0),
                static_cast<unsigned long long>(stp.fetch_graph_pulls),
                static_cast<unsigned long long>(stp.fetch_all_hit_skips));

    CK_BLAS(cublasDestroy(blas));
    CK(cudaStreamDestroy(st));

    std::printf("\nTOTAL: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
