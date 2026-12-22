#pragma once
// Vanilla MoE4 Logit Error Corrector (MGLC0001) for Muse-Glimmer 1.5 30B.
//
// Applies an ultra-lightweight hidden-space residual + diagonal + bias + temperature
// correction directly after output_norm and before LM Head projection:
//   u_corr = u * (1 + d) + SiLU(u @ W1^T + b1) @ W2^T + b2
//   effective_logit_scale = cfg.logit_scale * temp_scale
//
// Default OFF unless STRATA_MUSE_LOGIT_CORR_FILE is set; zero impact on existing contracts.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>

namespace strata::muse_glimmer::logit_corr {

static constexpr char kMagic[8] = {'M', 'G', 'L', 'C', '0', '0', '0', '1'};
static constexpr int kMaxRows = 64;

__global__ void k_mglc_proj1(
    const float* __restrict__ u,      // [rows, N]
    const float* __restrict__ w1,     // [rank, N]
    const float* __restrict__ b1,     // [rank]
    float* __restrict__ a1,           // [rows, rank]
    int N,
    int rank) {
    const int idx = blockIdx.x;
    const int row = idx / rank;
    const int r = idx - row * rank;
    const float* u_row = u + static_cast<size_t>(row) * static_cast<size_t>(N);
    const float* w_row = w1 + static_cast<size_t>(r) * static_cast<size_t>(N);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += u_row[i] * w_row[i];
    }

    // Warp + block reduction
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(mask, v, offset);
        }
        if (lane == 0) {
            const float h = v + b1[r];
            const float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(h, -30.0f), 30.0f)));
            a1[static_cast<size_t>(row) * static_cast<size_t>(rank) + r] = h * sig;
        }
    }
}

__global__ void k_mglc_apply(
    float* __restrict__ u,            // [rows, N] in-place
    const float* __restrict__ d,      // [N]
    const float* __restrict__ b2,     // [N]
    const float* __restrict__ a1,     // [rows, rank] or nullptr
    const float* __restrict__ w2,     // [N, rank] or nullptr
    int N,
    int rank,
    int rows) {
    const int total = rows * N;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int row = tid / N;
    const int col = tid - row * N;

    float val = u[tid] * (1.0f + d[col]) + b2[col];
    if (rank > 0 && a1 != nullptr && w2 != nullptr) {
        const float* a_row = a1 + static_cast<size_t>(row) * static_cast<size_t>(rank);
        const float* w_row = w2 + static_cast<size_t>(col) * static_cast<size_t>(rank);
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc += a_row[r] * w_row[r];
        }
        val += acc;
    }
    u[tid] = val;
}

struct LogitCorrector {
    int N = 0;
    int rank = 0;
    float temp_scale = 1.0f;
    float* d_diag = nullptr;
    float* d_b2 = nullptr;
    float* d_w1 = nullptr;
    float* d_b1 = nullptr;
    float* d_w2 = nullptr;
    float* d_a1 = nullptr;
    int a1_cap_rows = 0;

    bool valid() const { return d_diag != nullptr && N > 0; }

    void free_all() {
        auto cu_free = [](float*& p) {
            if (p != nullptr) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cu_free(d_diag);
        cu_free(d_b2);
        cu_free(d_w1);
        cu_free(d_b1);
        cu_free(d_w2);
        cu_free(d_a1);
        N = 0;
        rank = 0;
        temp_scale = 1.0f;
        a1_cap_rows = 0;
    }

    bool load(const char* path, int expected_N, std::string& err) {
        free_all();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = std::string("failed to open MGLC0001 file: ") + path;
            return false;
        }
        char magic[8] = {};
        if (!f.read(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) {
            err = "invalid MGLC0001 magic header";
            return false;
        }
        uint32_t hdr_n = 0;
        uint32_t hdr_r = 0;
        float hdr_alpha = 1.0f;
        if (!f.read(reinterpret_cast<char*>(&hdr_n), sizeof(hdr_n)) ||
            !f.read(reinterpret_cast<char*>(&hdr_r), sizeof(hdr_r)) ||
            !f.read(reinterpret_cast<char*>(&hdr_alpha), sizeof(hdr_alpha))) {
            err = "truncated MGLC0001 header";
            return false;
        }
        if (static_cast<int>(hdr_n) != expected_N) {
            err = "MGLC0001 hidden_dim mismatch";
            return false;
        }

        auto read_upload = [&](size_t count, float*& dst) -> bool {
            std::vector<float> host(count);
            if (!f.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(count * sizeof(float)))) {
                err = "truncated MGLC0001 tensor payload";
                return false;
            }
            if (cudaMalloc(&dst, count * sizeof(float)) != cudaSuccess) {
                err = "cudaMalloc failed for MGLC0001";
                return false;
            }
            if (cudaMemcpy(dst, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "cudaMemcpy failed for MGLC0001";
                return false;
            }
            return true;
        };

        N = static_cast<int>(hdr_n);
        rank = static_cast<int>(hdr_r);
        temp_scale = hdr_alpha;

        if (!read_upload(static_cast<size_t>(N), d_diag) ||
            !read_upload(static_cast<size_t>(N), d_b2)) {
            free_all();
            return false;
        }
        if (rank > 0) {
            if (!read_upload(static_cast<size_t>(rank) * static_cast<size_t>(N), d_w1) ||
                !read_upload(static_cast<size_t>(rank), d_b1) ||
                !read_upload(static_cast<size_t>(N) * static_cast<size_t>(rank), d_w2)) {
                free_all();
                return false;
            }
            a1_cap_rows = kMaxRows;
            if (cudaMalloc(&d_a1, static_cast<size_t>(a1_cap_rows) * static_cast<size_t>(rank) * sizeof(float)) != cudaSuccess) {
                err = "cudaMalloc failed for MGLC0001 scratch";
                free_all();
                return false;
            }
        }
        return true;
    }

    void apply(float* head, int rows, cudaStream_t stream) {
        if (!valid() || rows <= 0) return;
        const int block = 256;
        if (rank > 0) {
            // Process in chunks of a1_cap_rows to remain safe for wide prefill windows
            for (int r0 = 0; r0 < rows; r0 += a1_cap_rows) {
                const int cur_rows = (rows - r0 < a1_cap_rows) ? (rows - r0) : a1_cap_rows;
                float* h_ptr = head + static_cast<size_t>(r0) * static_cast<size_t>(N);
                k_mglc_proj1<<<cur_rows * rank, block, 0, stream>>>(h_ptr, d_w1, d_b1, d_a1, N, rank);
                const int total = cur_rows * N;
                k_mglc_apply<<<(total + block - 1) / block, block, 0, stream>>>(
                    h_ptr, d_diag, d_b2, d_a1, d_w2, N, rank, cur_rows);
            }
        } else {
            const int total = rows * N;
            k_mglc_apply<<<(total + block - 1) / block, block, 0, stream>>>(
                head, d_diag, d_b2, nullptr, nullptr, N, 0, rows);
        }
    }
};

}  // namespace strata::muse_glimmer::logit_corr
#endif
