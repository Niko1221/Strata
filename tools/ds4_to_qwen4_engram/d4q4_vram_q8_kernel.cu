// Strata Native CUDA 13.5 (sm_120 Blackwell) + C++20 Engine:
// 1. Real 194.56 GiB DS41214 Q8_0 shard3 -> 512 MiB VRAM Resident Q8_0 Cache
// 2. Fused CUDA 13.5 Q8_0 Gather + Register Dequantization -> BF16/FP32 Tensor Core cuBLAS Ridge Projection
// 3. Integrated C++20 Online Residual-L1 Overlay + Hakua-Memory Contradiction/False-Belief Gate
#include "d4q4_gguf_reader.hpp"
#include "d4q4_online_residual.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CUBLAS_CHECK(call)                                                                         \
    do {                                                                                           \
        cublasStatus_t st__ = (call);                                                              \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, int(st__));\
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

constexpr uint64_t kL14ByteOffset = 104449677888ULL;
constexpr uint32_t kRowBytes = 272;     // 8 blocks * (2B fp16 scale + 32B int8)
constexpr uint32_t kBlockBytes = 34;
constexpr uint32_t kHeadDim = 256;      // 8 * 32
constexpr uint32_t kNumHeads = 24;
constexpr uint32_t kSrcDim = kNumHeads * kHeadDim; // 6144
constexpr uint32_t kOutDim = 2048;

// Fused Q8_0 Gather + Register Dequant -> BF16 output [B, 6144]
// Grid: (B * 24, 1, 1), Block: (256, 1, 1) -> 1 thread per element in a 256-d head!
__global__ void fused_q8_gather_dequant_bf16_kernel(
    const uint8_t* __restrict__ vram_cache, // [num_slots, 272]
    const int32_t* __restrict__ slot_idx,   // [B, 24]
    __nv_bfloat16* __restrict__ out_bf16,   // [B, 6144]
    int total_heads) {
    const int head_linear = blockIdx.x;
    if (head_linear >= total_heads) return;
    const int tid = threadIdx.x; // 0..255
    const int blk = tid >> 5;    // 0..7
    const int lane = tid & 31;   // 0..31

    const int32_t slot = slot_idx[head_linear];
    const uint8_t* row_ptr = vram_cache + static_cast<size_t>(slot) * kRowBytes;
    const uint8_t* blk_ptr = row_ptr + blk * kBlockBytes;

    // Load 2-byte fp16 scale (unaligned safe via uint16_t assembly)
    const uint16_t raw_scale = static_cast<uint16_t>(blk_ptr[0]) |
                               (static_cast<uint16_t>(blk_ptr[1]) << 8);
    const __half h_scale = *reinterpret_cast<const __half*>(&raw_scale);
    const float scale = __half2float(h_scale);
    const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);

    out_bf16[static_cast<size_t>(head_linear) * kHeadDim + tid] =
        __float2bfloat16(scale * static_cast<float>(q));
}

// CPU reference dequant for exact numerical verification
void cpu_dequant_q8_row(const uint8_t* row_ptr, float* out256) {
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t* bp = row_ptr + blk * kBlockBytes;
        const uint16_t raw = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        // IEEE 754 binary16 -> float32
        const uint32_t sign = (raw & 0x8000u) << 16;
        const uint32_t exp = (raw >> 10) & 0x1Fu;
        const uint32_t mant = raw & 0x03FFu;
        uint32_t fbits = 0;
        if (exp == 0) {
            if (mant != 0) {
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                m &= 0x03FFu;
                fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            } else {
                fbits = sign;
            }
        } else if (exp == 31) {
            fbits = sign | 0x7F800000u | (mant << 13);
        } else {
            fbits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float scale = 0.0f;
        std::memcpy(&scale, &fbits, sizeof(float));
        for (int lane = 0; lane < 32; ++lane) {
            out256[blk * 32 + lane] = scale * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
        }
    }
}

} // namespace

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ out_bf16, // [B, 2048]
    const float* __restrict__ bias_f32,   // [2048]
    int B) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B && c < static_cast<int>(kOutDim)) {
        const size_t idx = static_cast<size_t>(b) * kOutDim + c;
        out_bf16[idx] = __float2bfloat16(__bfloat162float(out_bf16[idx]) + bias_f32[c]);
    }
}

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int runtime_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    std::printf("CUDA_DEVICE=%s sm_%d%d runtime=%d.%d\n",
                prop.name, prop.major, prop.minor, runtime_ver / 1000, (runtime_ver % 1000) / 10);

    // 1. Read 4,096 sorted real Q8_0 rows from 194.56 GiB DS41214 shard3 (L14)
    const char* shard3 =
        R"(H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf)";
    constexpr int kHotRows = 4096;
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint64_t> dist(0, 383999999ULL);
    std::vector<uint64_t> row_ids(kHotRows);
    for (int i = 0; i < kHotRows; ++i) row_ids[i] = dist(rng);
    std::sort(row_ids.begin(), row_ids.end());

    std::vector<uint8_t> h_hot(static_cast<size_t>(kHotRows) * kRowBytes);
    auto t_nvme0 = std::chrono::high_resolution_clock::now();
    {
        std::ifstream fp(shard3, std::ios::binary);
        if (!fp) {
            std::fprintf(stderr, "FAIL: cannot open shard3\n");
            return 1;
        }
        for (int i = 0; i < kHotRows; ++i) {
            fp.seekg(static_cast<std::streamoff>(kL14ByteOffset + row_ids[i] * kRowBytes));
            fp.read(reinterpret_cast<char*>(h_hot.data() + static_cast<size_t>(i) * kRowBytes),
                    kRowBytes);
        }
    }
    auto t_nvme1 = std::chrono::high_resolution_clock::now();
    const double nvme_cold_s = std::chrono::duration<double>(t_nvme1 - t_nvme0).count();

    // 2. Allocate 512 MiB VRAM Resident Q8_0 Cache on RTX 5060 Ti
    constexpr size_t kBudgetBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr size_t kSlots = kBudgetBytes / kRowBytes;
    uint8_t* d_cache = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cache, kSlots * kRowBytes));
    CUDA_CHECK(cudaMemcpy(d_cache, h_hot.data(), h_hot.size(), cudaMemcpyHostToDevice));

    // Allocate fused dequant buffer [64, 6144] BF16, Ridge projection weight [6144, 2048] BF16, output [64, 2048] BF16
    constexpr int kMaxB = 64;
    int32_t* d_idx = nullptr;
    __nv_bfloat16* d_emb = nullptr;
    __nv_bfloat16* d_w_ridge = nullptr;
    __nv_bfloat16* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_idx, sizeof(int32_t) * kMaxB * kNumHeads));
    CUDA_CHECK(cudaMalloc(&d_emb, sizeof(__nv_bfloat16) * kMaxB * kSrcDim));
    CUDA_CHECK(cudaMalloc(&d_w_ridge, sizeof(__nv_bfloat16) * kSrcDim * kOutDim));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(__nv_bfloat16) * kMaxB * kOutDim));

    std::vector<int32_t> h_idx(kMaxB * kNumHeads);
    for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = static_cast<int32_t>(i % kHotRows);
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), sizeof(int32_t) * h_idx.size(), cudaMemcpyHostToDevice));

    // Load REAL trained Ridge weights (BF16 [6144, 2048] + F32 bias [2048]) from GGUF v3!
    const std::string gguf_path =
        R"(H:\Strata\tools\ds4_to_qwen4_engram\out_real\ds4_to_qwen4_ple_ridge.gguf)";
    strata::d4q4::GgufV3Reader gguf(gguf_path);
    const auto w_bytes = gguf.read_tensor_bytes("ridge.weight");
    const auto b_bytes = gguf.read_tensor_bytes("ridge.bias");
    if (w_bytes.size() != sizeof(__nv_bfloat16) * kSrcDim * kOutDim ||
        b_bytes.size() != sizeof(float) * kOutDim) {
        std::fprintf(stderr, "FAIL: unexpected GGUF tensor byte sizes\n");
        return 1;
    }
    float* d_b_ridge = nullptr;
    CUDA_CHECK(cudaMalloc(&d_b_ridge, b_bytes.size()));
    CUDA_CHECK(cudaMemcpy(d_w_ridge, w_bytes.data(), w_bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_ridge, b_bytes.data(), b_bytes.size(), cudaMemcpyHostToDevice));
    std::printf("GGUF_LOADED=%s tensors=%zu kl_val=%.6f cos_ple_val=%.4f\n",
                gguf_path.c_str(), gguf.num_tensors(),
                gguf.get_f32("strata.engram.kl_val"),
                gguf.get_f32("strata.engram.cos_ple_val"));

    // Verify fused Q8_0 dequant accuracy against CPU reference on batch=1 (24 heads = 6144 elems)
    fused_q8_gather_dequant_bf16_kernel<<<kNumHeads, 256>>>(d_cache, d_idx, d_emb, kNumHeads);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_emb_check(kSrcDim);
    CUDA_CHECK(cudaMemcpy(h_emb_check.data(), d_emb, sizeof(__nv_bfloat16) * kSrcDim, cudaMemcpyDeviceToHost));

    double max_rel_err = 0.0;
    float cpu_ref[256];
    for (int h = 0; h < static_cast<int>(kNumHeads); ++h) {
        cpu_dequant_q8_row(h_hot.data() + static_cast<size_t>(h_idx[h]) * kRowBytes, cpu_ref);
        for (int j = 0; j < 256; ++j) {
            const float gpu_v = __bfloat162float(h_emb_check[h * 256 + j]);
            const double err = std::abs(gpu_v - cpu_ref[j]) / std::max<double>(std::abs(cpu_ref[j]), 1e-3);
            max_rel_err = std::max(max_rel_err, err);
        }
    }
    if (max_rel_err > 0.02) {
        std::fprintf(stderr, "FAIL: dequant max_rel_err=%.6f > 0.02\n", max_rel_err);
        return 1;
    }

    // 3. Benchmark Fused Q8_0 Gather+Dequant + cuBLAS BF16 Tensor Core Ridge GEMM (B=1 and B=64)
    cublasHandle_t cublas{};
    CUBLAS_CHECK(cublasCreate(&cublas));
    const float alpha = 1.0f, beta = 0.0f;

    auto run_step = [&](int B) {
        fused_q8_gather_dequant_bf16_kernel<<<B * kNumHeads, 256>>>(d_cache, d_idx, d_emb, B * kNumHeads);
        // Row-major [B, 6144] * [6144, 2048] == Col-major [2048, 6144] * [6144, B] -> [2048, B]
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            kOutDim, B, kSrcDim,
            &alpha,
            d_w_ridge, CUDA_R_16BF, kOutDim,
            d_emb, CUDA_R_16BF, kSrcDim,
            &beta,
            d_out, CUDA_R_16BF, kOutDim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        dim3 bgrid((kOutDim + 255) / 256, static_cast<unsigned int>(B));
        add_bias_bf16_kernel<<<bgrid, 256>>>(d_out, d_b_ridge, B);
    };

    // Warmup
    for (int i = 0; i < 20; ++i) { run_step(64); run_step(1); }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    constexpr int kIters64 = 200;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kIters64; ++i) run_step(64);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms64_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms64_total, ev0, ev1));
    const double b64_ms_per_tok = double(ms64_total) / (kIters64 * 64.0);

    constexpr int kIters1 = 500;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kIters1; ++i) run_step(1);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms1_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms1_total, ev0, ev1));
    const double b1_ms_per_tok = double(ms1_total) / double(kIters1);

    // 4. Verify C++20 Online Residual-L1 + Hakua-Memory Contradiction Gate in same binary
    strata::d4q4::OnlineResidualMemory online(2, 5, 0.25f);
    std::vector<float> logits(2048, 0.0f);
    logits[10] = 4.0f;
    std::vector<int32_t> suf = {101, 202, 303};
    strata::d4q4::ContradictionEvent ce{};
    online.upsert_fact(suf, logits, 42, 1, 0.05f, true, nullptr);
    const bool conflict = online.upsert_fact(suf, logits, 99, 2, 0.05f, true, &ce);
    online.apply_judge_verdict({strata::d4q4::OnlineResidualMemory::hash_suffix(suf), 3},
                               strata::d4q4::JudgeVerdict::ACCEPT_NEW, 0.98f);
    const bool fired = online.apply_longest_suffix(suf, logits);
    if (!conflict || !fired || logits[99] <= logits[10]) {
        std::fprintf(stderr, "FAIL: integrated online residual check failed\n");
        return 1;
    }

    std::printf("CUDA135_CPP20_FULL_STACK_OK\n");
    std::printf("vram_slots=%zu (512 MiB) nvme_cold_4096_s=%.3f dequant_max_rel_err=%.5f\n",
                kSlots, nvme_cold_s, max_rel_err);
    std::printf("fused_b64_ms_per_tok=%.5f (%.0f tok/s)\n", b64_ms_per_tok, 1000.0 / b64_ms_per_tok);
    std::printf("fused_b1_ms_per_tok=%.5f (%.0f tok/s)\n", b1_ms_per_tok, 1000.0 / b1_ms_per_tok);
    std::printf("hakua_contradiction_bridge=%s\n", ce.to_hakua_jsonl().c_str());

    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_cache));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_emb));
    CUDA_CHECK(cudaFree(d_w_ridge));
    CUDA_CHECK(cudaFree(d_b_ridge));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
