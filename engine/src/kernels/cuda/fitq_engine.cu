// src/kernels/cuda/fitq_engine.cu - Native FITQ GPU MoE engine & dense weight decoder.
// Underlying FITQ CUDA kernels: Copyright 2026 Morrowmake (Apache-2.0).

#include "strata/kernels/fitq_engine.hpp"
#include "strata/kernels/fitq_dense.hpp"
#include "fitq/fitq_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::kernels {

namespace {

inline size_t align_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("FITQ CUDA ") + what + ": " + cudaGetErrorString(e);
    return false;
}

__device__ __forceinline__ int d_gdn_perm(int j) { return (j < 16) ? (2 * j) : (2 * (j - 16) + 1); }

__global__ void k_qplane_to_f32(const uint8_t* __restrict__ q,
                                const __half* __restrict__ srow,
                                float* __restrict__ out,
                                int nrows, int ncols, float centre, float unit) {
    const size_t total = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(idx / static_cast<size_t>(ncols));
        const float s = __half2float(srow[r]) * unit;
        out[idx] = (static_cast<float>(q[idx]) - centre) * s;
    }
}

// Inverse FWHT along columns (each row split into blocks of B <= 8192) + optional in_signs multiply.
__global__ void k_fwht_rows(float* __restrict__ data, int nrows, int ncols, int B,
                            const uint32_t* __restrict__ in_signs) {
    extern __shared__ float sm[];
    const int nb = ncols / B;
    const size_t bid = static_cast<size_t>(blockIdx.x);
    const int row = static_cast<int>(bid / static_cast<size_t>(nb));
    const int blk = static_cast<int>(bid % static_cast<size_t>(nb));
    if (row >= nrows) return;
    const int col0 = blk * B;
    float* rowp = data + static_cast<size_t>(row) * static_cast<size_t>(ncols) + col0;
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);

    if (B == 1) {
        if (tid == 0 && in_signs != nullptr) {
            const uint32_t bit = (in_signs[col0 >> 5] >> (col0 & 31)) & 1u;
            if (bit) rowp[0] = -rowp[0];
        }
        return;
    }

    for (int i = tid; i < B; i += nt) sm[i] = rowp[i];
    for (int h = 1; h < B; h <<= 1) {
        __syncthreads();
        const int half = B >> 1;
        for (int idx = tid; idx < half; idx += nt) {
            const int grp = idx / h;
            const int rem = idx - grp * h;
            const int j = grp * (h << 1) + rem;
            const float a = sm[j], b = sm[j + h];
            sm[j] = a + b;
            sm[j + h] = a - b;
        }
    }
    __syncthreads();
    const float scale = rsqrtf(static_cast<float>(B));
    for (int i = tid; i < B; i += nt) {
        float v = sm[i] * scale;
        if (in_signs != nullptr) {
            const int col = col0 + i;
            if ((in_signs[col >> 5] >> (col & 31)) & 1u) v = -v;
        }
        rowp[i] = v;
    }
}

// Inverse FWHT along rows (each col split into blocks of B <= 256) + optional out_signs multiply.
// Each CTA handles 1 vertical block of B rows x 32 columns (coalesced).
__global__ void k_fwht_cols(float* __restrict__ data, int nrows, int ncols, int B,
                            const uint32_t* __restrict__ out_signs) {
    extern __shared__ float sm[];  // [B][32]
    const int nrb = nrows / B;
    const int ncb = (ncols + 31) / 32;
    const size_t bid = static_cast<size_t>(blockIdx.x);
    const int rb = static_cast<int>(bid / static_cast<size_t>(ncb));
    const int cb = static_cast<int>(bid % static_cast<size_t>(ncb));
    if (rb >= nrb) return;
    const int row0 = rb * B;
    const int col0 = cb * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);

    for (int idx = tid; idx < B * 32; idx += nt) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int col = col0 + c;
        sm[idx] = (col < ncols) ? data[static_cast<size_t>(row0 + r) * ncols + col] : 0.0f;
    }
    for (int h = 1; h < B; h <<= 1) {
        __syncthreads();
        const int total_pairs = (B >> 1) * 32;
        for (int idx = tid; idx < total_pairs; idx += nt) {
            const int c = idx & 31;
            const int p = idx >> 5;
            const int grp = p / h;
            const int rem = p - grp * h;
            const int r0 = grp * (h << 1) + rem;
            const int r1 = r0 + h;
            const float a = sm[(r0 << 5) + c], b = sm[(r1 << 5) + c];
            sm[(r0 << 5) + c] = a + b;
            sm[(r1 << 5) + c] = a - b;
        }
    }
    __syncthreads();
    const float scale = rsqrtf(static_cast<float>(B));
    for (int idx = tid; idx < B * 32; idx += nt) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int col = col0 + c;
        if (col < ncols) {
            float v = sm[idx] * scale;
            if (out_signs != nullptr) {
                const int row = row0 + r;
                if ((out_signs[row >> 5] >> (row & 31)) & 1u) v = -v;
            }
            data[static_cast<size_t>(row0 + r) * ncols + col] = v;
        }
    }
}

__global__ void k_gdn_perm_f32(const float* __restrict__ src, float* __restrict__ dst,
                               int nrows, int ncols, int mode) {
    const size_t total = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(idx / static_cast<size_t>(ncols));
        const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(ncols));
        int sr = r, sc = c;
        if (mode == 1) {  // QkvVRows: [8192, 2048], permute V rows [4096..8192)
            if (r >= 4096) {
                const int j = (r - 4096) >> 7;
                const int rem = (r - 4096) & 127;
                sr = 4096 + (d_gdn_perm(j) << 7) + rem;
            }
        } else if (mode == 2) {  // GateRows: [4096, 2048]
            const int j = r >> 7;
            const int rem = r & 127;
            sr = (d_gdn_perm(j) << 7) + rem;
        } else if (mode == 3) {  // OutCols: [2048, 4096]
            const int j = c >> 7;
            const int rem = c & 127;
            sc = (d_gdn_perm(j) << 7) + rem;
        }
        dst[idx] = src[static_cast<size_t>(sr) * static_cast<size_t>(ncols) + sc];
    }
}

// 1 warp (32 lanes) quantizes one 32-element GGML Q8_0 block (34 bytes: fp16 d + int8 qs[32]).
template <bool FROM_BF16>
__global__ void k_to_q8_0(const void* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    float v = 0.0f;
    if constexpr (FROM_BF16) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(src)[b * 32 + lane];
        v = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
        v = reinterpret_cast<const float*>(src)[b * 32 + lane];
    }
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const __half d_h = __float2half(amax / 127.0f);
    const float d = __half2float(d_h);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    uint8_t* out = dst + b * 34;
    if (lane == 0) {
        const uint16_t bits = __half_as_ushort(d_h);
        out[0] = static_cast<uint8_t>(bits & 0xFFu);
        out[1] = static_cast<uint8_t>(bits >> 8);
    }
    out[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const __nv_bfloat16 b = __float2bfloat16_rn(src[i]);
        dst[i] = *reinterpret_cast<const uint16_t*>(&b);
    }
}

__global__ void k_fill_identity(int32_t* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

inline float fitq_epilogue_scale(double unit, uint32_t rot_in, uint32_t rot_out) {
    const double d = 127.0 * std::sqrt(static_cast<double>(rot_in)) * std::sqrt(static_cast<double>(rot_out));
    return static_cast<float>(unit / d);
}

}  // namespace

bool fitq_decode_dense_to_f32(const strata::core::FitqFile& file,
                              const strata::core::FitqTensor& tensor,
                              float* d_out,
                              FitqGdnPerm perm,
                              void* stream,
                              std::string& err) {
    if (tensor.shape.size() != 2) {
        err = "FITQ dense decode '" + tensor.name + "': expected 2D shape";
        return false;
    }
    const int N = static_cast<int>(tensor.shape[0]);
    const int K = static_cast<int>(tensor.shape[1]);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (tensor.kind != strata::core::FitqKind::Packed && tensor.kind != strata::core::FitqKind::Plain8) {
        err = "FITQ dense decode '" + tensor.name + "': expected packed or plain8";
        return false;
    }

    const uint8_t* h_srow = file.part_ptr(tensor.s_row, err);
    if (!h_srow) return false;
    const uint8_t* h_osign = tensor.out_signs.present() ? file.part_ptr(tensor.out_signs, err) : nullptr;
    if (tensor.out_signs.present() && !h_osign) return false;
    const uint8_t* h_isign = nullptr;
    size_t isign_bytes = 0;
    if (!tensor.sign_in.empty()) {
        const auto* st = file.find(tensor.sign_in);
        if (!st || !st->bits.present()) {
            err = "FITQ dense decode '" + tensor.name + "': missing sign_in '" + tensor.sign_in + "'";
            return false;
        }
        h_isign = file.part_ptr(st->bits, err);
        if (!h_isign) return false;
        isign_bytes = static_cast<size_t>(st->bits.size);
    }

    uint8_t* d_q = nullptr;
    __half* d_srow = nullptr;
    uint32_t* d_isign = nullptr;
    uint32_t* d_osign = nullptr;
    float* d_tmp = nullptr;

    auto cleanup = [&]() {
        if (d_q) cudaFree(d_q);
        if (d_srow) cudaFree(d_srow);
        if (d_isign) cudaFree(d_isign);
        if (d_osign) cudaFree(d_osign);
        if (d_tmp) cudaFree(d_tmp);
    };

    if (!ck(cudaMalloc(&d_q, static_cast<size_t>(N) * K), "malloc d_q", err) ||
        !ck(cudaMalloc(&d_srow, static_cast<size_t>(tensor.s_row.size)), "malloc d_srow", err)) {
        cleanup();
        return false;
    }
    if (h_isign && !ck(cudaMalloc(&d_isign, isign_bytes), "malloc d_isign", err)) { cleanup(); return false; }
    if (h_osign && !ck(cudaMalloc(&d_osign, static_cast<size_t>(tensor.out_signs.size)), "malloc d_osign", err)) { cleanup(); return false; }
    if (perm != FitqGdnPerm::None && !ck(cudaMalloc(&d_tmp, static_cast<size_t>(N) * K * sizeof(float)), "malloc d_tmp", err)) {
        cleanup();
        return false;
    }

    if (tensor.kind == strata::core::FitqKind::Plain8) {
        const uint8_t* h_u8 = file.part_ptr(tensor.u8, err);
        if (!h_u8) { cleanup(); return false; }
        if (!ck(cudaMemcpyAsync(d_q, h_u8, static_cast<size_t>(N) * K, cudaMemcpyHostToDevice, cs), "H2D plain8", err)) {
            cleanup();
            return false;
        }
    } else {
        const uint8_t* h_streams = file.part_ptr(tensor.streams, err);
        if (!h_streams) { cleanup(); return false; }
        const size_t rep_bytes = strata::core::fitq_repacked_bytes(tensor.code, static_cast<uint32_t>(N), static_cast<uint32_t>(K));
        void* d_raw = nullptr;
        void* d_rep = nullptr;
        if (!ck(cudaMalloc(&d_raw, static_cast<size_t>(tensor.streams.size)), "malloc d_raw", err) ||
            !ck(cudaMalloc(&d_rep, rep_bytes), "malloc d_rep", err)) {
            if (d_raw) cudaFree(d_raw);
            if (d_rep) cudaFree(d_rep);
            cleanup();
            return false;
        }
        bool ok = ck(cudaMemcpyAsync(d_raw, h_streams, static_cast<size_t>(tensor.streams.size), cudaMemcpyHostToDevice, cs), "H2D streams", err);
        if (ok) {
            fitq_detail::launch_repack(static_cast<const uint32_t*>(d_raw), N, K,
                                       static_cast<int>(strata::core::fitq_code_words(tensor.code)),
                                       static_cast<uint4*>(d_rep), cs);
            fitq_detail::launch_qplane(static_cast<int>(tensor.code), static_cast<const uint4*>(d_rep), N, K, d_q, cs);
            ok = ck(cudaStreamSynchronize(cs), "sync qplane", err);
        }
        cudaFree(d_raw);
        cudaFree(d_rep);
        if (!ok) { cleanup(); return false; }
    }

    if (!ck(cudaMemcpyAsync(d_srow, h_srow, static_cast<size_t>(tensor.s_row.size), cudaMemcpyHostToDevice, cs), "H2D s_row", err)) {
        cleanup();
        return false;
    }
    if (h_isign && !ck(cudaMemcpyAsync(d_isign, h_isign, isign_bytes, cudaMemcpyHostToDevice, cs), "H2D isign", err)) {
        cleanup();
        return false;
    }
    if (h_osign && !ck(cudaMemcpyAsync(d_osign, h_osign, static_cast<size_t>(tensor.out_signs.size), cudaMemcpyHostToDevice, cs), "H2D osign", err)) {
        cleanup();
        return false;
    }

    float* work_f32 = (perm != FitqGdnPerm::None) ? d_tmp : d_out;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    {
        const int blocks = static_cast<int>(std::min<size_t>((total + 255u) / 256u, 65535u));
        k_qplane_to_f32<<<blocks, 256, 0, cs>>>(
            d_q, d_srow, work_f32, N, K,
            strata::core::fitq_code_centre(tensor.code),
            static_cast<float>(tensor.unit));
    }

    // Inverse FWHT along K (rot_in) + sign_in
    if (tensor.rot_in > 1 || d_isign != nullptr) {
        const int B = static_cast<int>(tensor.rot_in);
        const int nb = K / B;
        const int total_blks = N * nb;
        const int threads = (B >= 512) ? 256 : std::max(32, B);
        const size_t smem = (B > 1) ? static_cast<size_t>(B) * sizeof(float) : 0;
        k_fwht_rows<<<total_blks, threads, smem, cs>>>(work_f32, N, K, B, d_isign);
    }

    // Inverse FWHT along N (rot_out) + out_signs
    if (tensor.rot_out > 1 || d_osign != nullptr) {
        const int B = static_cast<int>(tensor.rot_out);
        const int nrb = N / B;
        const int ncb = (K + 31) / 32;
        const int total_blks = nrb * ncb;
        const size_t smem = static_cast<size_t>(B) * 32u * sizeof(float);
        k_fwht_cols<<<total_blks, 256, smem, cs>>>(work_f32, N, K, B, d_osign);
    }

    if (perm != FitqGdnPerm::None) {
        const int blocks = static_cast<int>(std::min<size_t>((total + 255u) / 256u, 65535u));
        k_gdn_perm_f32<<<blocks, 256, 0, cs>>>(work_f32, d_out, N, K, static_cast<int>(perm));
    }

    const bool ok = ck(cudaStreamSynchronize(cs), "sync dense decode", err);
    cleanup();
    return ok;
}

bool fitq_decode_plain8_rows_to_q8_0(const strata::core::FitqFile& file,
                                     const strata::core::FitqTensor& tensor,
                                     void* d_q8,
                                     void* stream,
                                     std::string& err) {
    if (tensor.kind != strata::core::FitqKind::Plain8 || tensor.shape.size() != 2 || tensor.rot_out != 1) {
        err = "FITQ plain8 chunk decode: expected 2D plain8 with rot_out==1";
        return false;
    }
    const int N = static_cast<int>(tensor.shape[0]);
    const int K = static_cast<int>(tensor.shape[1]);
    if (K % 32 != 0) { err = "FITQ plain8 chunk decode: K not multiple of 32"; return false; }
    const uint8_t* h_u8 = file.part_ptr(tensor.u8, err);
    const uint8_t* h_sr = file.part_ptr(tensor.s_row, err);
    if (!h_u8 || !h_sr) return false;
    const uint8_t* h_isign = nullptr;
    size_t isign_bytes = 0;
    if (!tensor.sign_in.empty()) {
        const auto* st = file.find(tensor.sign_in);
        if (!st || !st->bits.present()) { err = "FITQ plain8 chunk decode: missing sign_in"; return false; }
        h_isign = file.part_ptr(st->bits, err);
        if (!h_isign) return false;
        isign_bytes = static_cast<size_t>(st->bits.size);
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int chunk_rows = 16384;
    uint8_t* d_q = nullptr;
    __half* d_sr = nullptr;
    float* d_f32 = nullptr;
    uint32_t* d_isign = nullptr;
    auto cleanup = [&]() {
        if (d_q) cudaFree(d_q);
        if (d_sr) cudaFree(d_sr);
        if (d_f32) cudaFree(d_f32);
        if (d_isign) cudaFree(d_isign);
    };
    if (!ck(cudaMalloc(&d_q, static_cast<size_t>(chunk_rows) * K), "malloc chunk d_q", err) ||
        !ck(cudaMalloc(&d_sr, static_cast<size_t>(chunk_rows) * sizeof(__half)), "malloc chunk d_sr", err) ||
        !ck(cudaMalloc(&d_f32, static_cast<size_t>(chunk_rows) * K * sizeof(float)), "malloc chunk d_f32", err)) {
        cleanup(); return false;
    }
    if (h_isign) {
        if (!ck(cudaMalloc(&d_isign, isign_bytes), "malloc chunk isign", err) ||
            !ck(cudaMemcpyAsync(d_isign, h_isign, isign_bytes, cudaMemcpyHostToDevice, cs), "H2D chunk isign", err)) {
            cleanup(); return false;
        }
    }

    const size_t q8_row_bytes = static_cast<size_t>(K / 32) * 34u;
    uint8_t* dst_base = static_cast<uint8_t*>(d_q8);
    const float centre = strata::core::fitq_code_centre(tensor.code);
    const float unit = static_cast<float>(tensor.unit);
    const int B = static_cast<int>(tensor.rot_in);
    const int nb = K / B;
    const int fwht_threads = (B >= 512) ? 256 : std::max(32, B);
    const size_t fwht_smem = (B > 1) ? static_cast<size_t>(B) * sizeof(float) : 0;

    for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int nr = std::min(chunk_rows, N - r0);
        const size_t elems = static_cast<size_t>(nr) * static_cast<size_t>(K);
        if (!ck(cudaMemcpyAsync(d_q, h_u8 + static_cast<size_t>(r0) * K, elems, cudaMemcpyHostToDevice, cs), "H2D lm_head u8", err) ||
            !ck(cudaMemcpyAsync(d_sr, h_sr + static_cast<size_t>(r0) * 2u, static_cast<size_t>(nr) * 2u, cudaMemcpyHostToDevice, cs), "H2D lm_head srow", err)) {
            cleanup(); return false;
        }
        const int blocks = static_cast<int>(std::min<size_t>((elems + 255u) / 256u, 65535u));
        k_qplane_to_f32<<<blocks, 256, 0, cs>>>(d_q, d_sr, d_f32, nr, K, centre, unit);
        if (B > 1 || d_isign != nullptr) {
            k_fwht_rows<<<nr * nb, fwht_threads, fwht_smem, cs>>>(d_f32, nr, K, B, d_isign);
        }
        fitq_f32_to_q8_0(d_f32, dst_base + static_cast<size_t>(r0) * q8_row_bytes, nr, K, stream);
    }
    const bool ok = ck(cudaStreamSynchronize(cs), "sync lm_head decode", err);
    cleanup();
    return ok;
}

void fitq_f32_to_q8_0(const float* d_in, void* d_q8, int64_t n_rows, int64_t n_cols, void* stream) {
    const int64_t n_blocks = (n_rows * n_cols) / 32;
    const int warps_per_cta = 8;
    const int grid = static_cast<int>((n_blocks + warps_per_cta - 1) / warps_per_cta);
    k_to_q8_0<false><<<grid, warps_per_cta * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_in, static_cast<uint8_t*>(d_q8), n_blocks);
}

void fitq_bf16_to_q8_0(const uint16_t* d_in, void* d_q8, int64_t n_rows, int64_t n_cols, void* stream) {
    const int64_t n_blocks = (n_rows * n_cols) / 32;
    const int warps_per_cta = 8;
    const int grid = static_cast<int>((n_blocks + warps_per_cta - 1) / warps_per_cta);
    k_to_q8_0<true><<<grid, warps_per_cta * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_in, static_cast<uint8_t*>(d_q8), n_blocks);
}

void fitq_f32_to_bf16(const float* d_in, uint16_t* d_bf16, int64_t count, void* stream) {
    const int grid = static_cast<int>((count + 255) / 256);
    k_f32_to_bf16<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_in, d_bf16, count);
}

void fitq_int8row_to_q8_0_host(const uint8_t* u8, const uint16_t* scale_f16,
                               void* q8_dst, int64_t n_rows, int64_t n_cols) {
    const int64_t bpr = n_cols / 32;
    uint8_t* dst = static_cast<uint8_t*>(q8_dst);
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint16_t d = scale_f16[r];
        const uint8_t d0 = static_cast<uint8_t>(d & 0xFFu);
        const uint8_t d1 = static_cast<uint8_t>(d >> 8);
        const uint8_t* src_row = u8 + r * n_cols;
        uint8_t* dst_row = dst + r * bpr * 34;
        for (int64_t b = 0; b < bpr; ++b) {
            uint8_t* blk = dst_row + b * 34;
            blk[0] = d0;
            blk[1] = d1;
            const uint8_t* s = src_row + b * 32;
            for (int k = 0; k < 32; ++k) {
                blk[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(s[k]) - 128));
            }
        }
    }
}

FitqMoeStore::~FitqMoeStore() { unload(); }

void FitqMoeStore::unload() {
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
    if (work_) { cudaFree(work_); work_ = nullptr; }
    arena_bytes_ = 0;
    work_bytes_ = 0;
    layers_.clear();
}

bool FitqMoeStore::load(const strata::core::FitqFile& file,
                        int n_layers, int n_experts, int topk, int dims, int width,
                        std::string& err, int lb, int le) {
    unload();
    if (le < 0 || le > n_layers) le = n_layers;
    if (lb < 0 || lb >= le) { err = "FitqMoeStore: invalid layer range"; return false; }

    int dev = 0;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDevice(&dev), "cudaGetDevice", err) ||
        !ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties", err)) {
        return false;
    }
    sms_ = prop.multiProcessorCount;
    n_layers_ = n_layers;
    lb_ = lb;
    le_ = le;
    n_experts_ = n_experts;
    topk_ = topk;
    dims_ = dims;
    width_ = width;

    const int gu_n = 2 * width;
    const int gu_k = dims;
    const int dn_n = dims;
    const int dn_k = width;

    // Pass 1: validate all expert tensors & compute exact VRAM arena layout
    struct ExpRec {
        const strata::core::FitqTensor* gu = nullptr;
        const strata::core::FitqTensor* dn = nullptr;
        const strata::core::FitqTensor* dn_sign = nullptr;
    };
    const int nl = le - lb;
    std::vector<std::vector<ExpRec>> recs(static_cast<size_t>(nl), std::vector<ExpRec>(static_cast<size_t>(n_experts)));
    std::vector<const strata::core::FitqTensor*> gu_signs(static_cast<size_t>(nl), nullptr);

    size_t pos = 0;
    size_t max_raw_bytes = 0;
    const size_t moew_bytes_per_layer = static_cast<size_t>(2 * n_experts) * sizeof(tf_fitq::MoeW);
    const size_t of_bytes_per_layer = static_cast<size_t>(2 * n_experts);

    for (int li = 0; li < nl; ++li) {
        const int L = lb + li;
        const std::string lpref = "model.language_model.layers." + std::to_string(L) + ".mlp.experts.";
        for (int e = 0; e < n_experts; ++e) {
            const std::string ep = lpref + std::to_string(e);
            const auto* gu = file.find(ep + ".gate_up");
            const auto* dn = file.find(ep + ".down");
            if (!gu || !dn) {
                err = "FitqMoeStore: missing expert " + ep;
                return false;
            }
            if (gu->kind != strata::core::FitqKind::Packed || dn->kind != strata::core::FitqKind::Packed) {
                err = "FitqMoeStore: expected packed code on " + ep;
                return false;
            }
            if (gu->shape.size() != 2 || gu->shape[0] != gu_n || gu->shape[1] != gu_k ||
                dn->shape.size() != 2 || dn->shape[0] != dn_n || dn->shape[1] != dn_k) {
                err = "FitqMoeStore: unexpected shape on " + ep;
                return false;
            }
            if (e == 0 && !gu->sign_in.empty()) {
                gu_signs[static_cast<size_t>(li)] = file.find(gu->sign_in);
                if (!gu_signs[static_cast<size_t>(li)]) {
                    err = "FitqMoeStore: missing sign_in " + gu->sign_in;
                    return false;
                }
            }
            const strata::core::FitqTensor* ds = nullptr;
            if (!dn->sign_in.empty()) {
                ds = file.find(dn->sign_in);
                if (!ds) { err = "FitqMoeStore: missing sign_in " + dn->sign_in; return false; }
            }
            recs[static_cast<size_t>(li)][static_cast<size_t>(e)] = {gu, dn, ds};

            const size_t gu_rep = strata::core::fitq_repacked_bytes(gu->code, static_cast<uint32_t>(gu_n), static_cast<uint32_t>(gu_k));
            const size_t dn_rep = strata::core::fitq_repacked_bytes(dn->code, static_cast<uint32_t>(dn_n), static_cast<uint32_t>(dn_k));
            pos = align_up(pos, 64) + gu_rep;
            pos = align_up(pos, 16) + static_cast<size_t>(gu->s_row.size);
            if (gu->out_signs.present()) pos = align_up(pos, 16) + static_cast<size_t>(gu->out_signs.size);
            pos = align_up(pos, 64) + dn_rep;
            pos = align_up(pos, 16) + static_cast<size_t>(dn->s_row.size);
            if (dn->out_signs.present()) pos = align_up(pos, 16) + static_cast<size_t>(dn->out_signs.size);
            max_raw_bytes = std::max<size_t>(max_raw_bytes, static_cast<size_t>(gu->streams.size));
            max_raw_bytes = std::max<size_t>(max_raw_bytes, static_cast<size_t>(dn->streams.size));
        }
        // Per-layer metadata: MoeW[2*E], gu_sign, dn_signs[E], of[2*E]
        pos = align_up(pos, 64) + moew_bytes_per_layer;
        if (gu_signs[static_cast<size_t>(li)]) pos = align_up(pos, 16) + static_cast<size_t>(gu_signs[static_cast<size_t>(li)]->bits.size);
        if (recs[static_cast<size_t>(li)][0].dn_sign) {
            pos = align_up(pos, 16) + static_cast<size_t>(n_experts) * static_cast<size_t>(recs[static_cast<size_t>(li)][0].dn_sign->bits.size);
        }
        pos = align_up(pos, 16) + of_bytes_per_layer;
    }
    pos = align_up(pos, 256);

    if (!ck(cudaMalloc(&arena_, pos), "cudaMalloc MoE arena", err)) return false;
    arena_bytes_ = pos;

    // Temporary staging buffer for raw streams H2D + repack
    void* d_stage = nullptr;
    if (!ck(cudaMalloc(&d_stage, align_up(max_raw_bytes, 256)), "cudaMalloc stage", err)) {
        unload();
        return false;
    }

    cudaStream_t cs = nullptr;
    if (!ck(cudaStreamCreate(&cs), "cudaStreamCreate", err)) {
        cudaFree(d_stage);
        unload();
        return false;
    }

    layers_.assign(static_cast<size_t>(n_layers), LayerDesc{});
    uint8_t* base = static_cast<uint8_t*>(arena_);
    size_t cur = 0;

    std::vector<tf_fitq::MoeW> h_moew(static_cast<size_t>(2 * n_experts));
    std::vector<uint8_t> h_of(static_cast<size_t>(2 * n_experts));
    std::vector<uint8_t> h_dn_signs;

    auto upload_and_repack = [&](const strata::core::FitqTensor* t, int n, int k,
                                 tf_fitq::MoeW& out_w) -> bool {
        const uint8_t* h_st = file.part_ptr(t->streams, err);
        const uint8_t* h_sr = file.part_ptr(t->s_row, err);
        const uint8_t* h_os = t->out_signs.present() ? file.part_ptr(t->out_signs, err) : nullptr;
        if (!h_st || !h_sr || (t->out_signs.present() && !h_os)) return false;

        const size_t rep_bytes = strata::core::fitq_repacked_bytes(t->code, static_cast<uint32_t>(n), static_cast<uint32_t>(k));
        cur = align_up(cur, 64);
        uint4* d_w = reinterpret_cast<uint4*>(base + cur);
        cur += rep_bytes;

        cur = align_up(cur, 16);
        uint16_t* d_sr = reinterpret_cast<uint16_t*>(base + cur);
        cur += static_cast<size_t>(t->s_row.size);

        uint32_t* d_os = nullptr;
        if (h_os) {
            cur = align_up(cur, 16);
            d_os = reinterpret_cast<uint32_t*>(base + cur);
            cur += static_cast<size_t>(t->out_signs.size);
        }

        if (!ck(cudaMemcpyAsync(d_stage, h_st, static_cast<size_t>(t->streams.size), cudaMemcpyHostToDevice, cs), "H2D expert streams", err)) return false;
        fitq_detail::launch_repack(static_cast<const uint32_t*>(d_stage), n, k,
                                   static_cast<int>(strata::core::fitq_code_words(t->code)), d_w, cs);
        if (!ck(cudaMemcpyAsync(d_sr, h_sr, static_cast<size_t>(t->s_row.size), cudaMemcpyHostToDevice, cs), "H2D expert s_row", err)) return false;
        if (h_os && !ck(cudaMemcpyAsync(d_os, h_os, static_cast<size_t>(t->out_signs.size), cudaMemcpyHostToDevice, cs), "H2D expert out_signs", err)) return false;

        out_w.w = d_w;
        out_w.srow = d_sr;
        out_w.osign = d_os;
        out_w.g = fitq_epilogue_scale(t->unit, t->rot_in, t->rot_out);
        out_w.c = strata::core::fitq_code_centre(t->code);
        out_w.bo = static_cast<int>(t->rot_out);
        out_w.pad = 0;
        return true;
    };

    for (int li = 0; li < nl; ++li) {
        const int L = lb + li;
        LayerDesc& ld = layers_[static_cast<size_t>(L)];
        ld.ngu = 0;
        ld.ndn = 0;
        auto add_code = [](uint8_t* codes, int& ng, uint8_t c) -> uint8_t {
            for (int i = 0; i < ng; ++i) if (codes[i] == c) return static_cast<uint8_t>(i);
            codes[ng] = c;
            return static_cast<uint8_t>(ng++);
        };

        for (int e = 0; e < n_experts; ++e) {
            const ExpRec& r = recs[static_cast<size_t>(li)][static_cast<size_t>(e)];
            if (!upload_and_repack(r.gu, gu_n, gu_k, h_moew[static_cast<size_t>(e)]) ||
                !upload_and_repack(r.dn, dn_n, dn_k, h_moew[static_cast<size_t>(n_experts + e)])) {
                cudaStreamDestroy(cs);
                cudaFree(d_stage);
                unload();
                return false;
            }
            h_of[static_cast<size_t>(e)] = add_code(ld.gu_codes, ld.ngu, static_cast<uint8_t>(r.gu->code));
            h_of[static_cast<size_t>(n_experts + e)] = add_code(ld.dn_codes, ld.ndn, static_cast<uint8_t>(r.dn->code));
        }
        ld.single_gu = (ld.ngu == 1) ? static_cast<int>(ld.gu_codes[0]) : -1;
        ld.single_dn = (ld.ndn == 1) ? static_cast<int>(ld.dn_codes[0]) : -1;
        ld.dn_rot_in = static_cast<int>(recs[static_cast<size_t>(li)][0].dn->rot_in);
        if (ld.dn_rot_in != 256 && ld.dn_rot_in != 512) {
            err = "FitqMoeStore: unsupported down_proj rot_in=" + std::to_string(ld.dn_rot_in);
            cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
        }

        // Upload MoeW[2*E]
        cur = align_up(cur, 64);
        ld.gu_w = reinterpret_cast<uint64_t>(base + cur);
        ld.dn_w = reinterpret_cast<uint64_t>(base + cur + static_cast<size_t>(n_experts) * sizeof(tf_fitq::MoeW));
        if (!ck(cudaMemcpyAsync(base + cur, h_moew.data(), moew_bytes_per_layer, cudaMemcpyHostToDevice, cs), "H2D MoeW", err)) {
            cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
        }
        cur += moew_bytes_per_layer;

        // Upload shared gu sign_in
        if (gu_signs[static_cast<size_t>(li)]) {
            const auto* gs = gu_signs[static_cast<size_t>(li)];
            const uint8_t* h_g = file.part_ptr(gs->bits, err);
            if (!h_g) { cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false; }
            cur = align_up(cur, 16);
            ld.gu_signs = reinterpret_cast<uint64_t>(base + cur);
            if (!ck(cudaMemcpyAsync(base + cur, h_g, static_cast<size_t>(gs->bits.size), cudaMemcpyHostToDevice, cs), "H2D gu_sign", err)) {
                cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
            }
            cur += static_cast<size_t>(gs->bits.size);
        }

        // Upload packed per-expert dn sign_in
        if (recs[static_cast<size_t>(li)][0].dn_sign) {
            const size_t sb = static_cast<size_t>(recs[static_cast<size_t>(li)][0].dn_sign->bits.size);
            ld.dn_sstride = static_cast<int>(sb / 4u);
            h_dn_signs.resize(static_cast<size_t>(n_experts) * sb);
            for (int e = 0; e < n_experts; ++e) {
                const uint8_t* h_d = file.part_ptr(recs[static_cast<size_t>(li)][static_cast<size_t>(e)].dn_sign->bits, err);
                if (!h_d) { cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false; }
                std::memcpy(h_dn_signs.data() + static_cast<size_t>(e) * sb, h_d, sb);
            }
            cur = align_up(cur, 16);
            ld.dn_signs = reinterpret_cast<uint64_t>(base + cur);
            if (!ck(cudaMemcpyAsync(base + cur, h_dn_signs.data(), h_dn_signs.size(), cudaMemcpyHostToDevice, cs), "H2D dn_signs", err)) {
                cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
            }
            cur += h_dn_signs.size();
        }

        // Upload of[2*E]
        cur = align_up(cur, 16);
        ld.gu_of = reinterpret_cast<uint64_t>(base + cur);
        ld.dn_of = reinterpret_cast<uint64_t>(base + cur + static_cast<size_t>(n_experts));
        if (!ck(cudaMemcpyAsync(base + cur, h_of.data(), of_bytes_per_layer, cudaMemcpyHostToDevice, cs), "H2D of", err)) {
            cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
        }
        cur += of_bytes_per_layer;

        // Sync once per layer so staging host buffers (h_moew, h_of, h_dn_signs) can be reused safely
        if (!ck(cudaStreamSynchronize(cs), "sync layer upload", err)) {
            cudaStreamDestroy(cs); cudaFree(d_stage); unload(); return false;
        }
    }

    cudaStreamDestroy(cs);
    cudaFree(d_stage);

    // Allocate shared CUDA-graph-safe Work scratch (default 4096 when native dense frees 489 MiB VRAM, else 2048)
    const char* nd_env = std::getenv("STRATA_FITQ_NATIVE_DENSE");
    max_chunk_ = (nd_env != nullptr && nd_env[0] != '\0' && nd_env[0] != '0') ? 4096 : 2048;
    if (const char* ev = std::getenv("STRATA_FITQ_MOE_CHUNK"); ev != nullptr && ev[0] != '\0') {
        const int v = std::atoi(ev);
        if (v >= 64 && v <= 4096) max_chunk_ = v;
    }
    const size_t pairs = static_cast<size_t>(max_chunk_) * static_cast<size_t>(topk_);
    max_nseg_ = static_cast<int>(std::min<size_t>(pairs, static_cast<size_t>(n_experts_ + 1)) + pairs / 16u);
    constexpr size_t kKsSlots = 2048;
    const size_t ld_in = strata::core::fitq_row_pitch(static_cast<uint32_t>(dims_));
    const size_t ld_dn = strata::core::fitq_row_pitch(static_cast<uint32_t>(width_));

    size_t wpos = 256;
    auto carve = [&](size_t bytes) -> size_t {
        const size_t o = wpos;
        wpos = align_up(wpos + bytes, 256);
        return o;
    };
    const size_t o_xbf16   = carve(static_cast<size_t>(max_chunk_) * dims_ * sizeof(uint16_t));
    const size_t o_xin     = carve(static_cast<size_t>(max_chunk_) * ld_in);
    const size_t o_amax_in = carve(static_cast<size_t>(max_chunk_) * sizeof(float));
    const size_t o_sum_in  = carve(static_cast<size_t>(max_chunk_) * sizeof(int32_t));
    const size_t o_hgu     = carve(pairs * static_cast<size_t>(2 * width_) * sizeof(uint16_t));
    const size_t o_xdn     = carve(pairs * ld_dn);
    const size_t o_amax_dn = carve(pairs * sizeof(float));
    const size_t o_sum_dn  = carve(pairs * sizeof(int32_t));
    const size_t o_members = carve(pairs * sizeof(int32_t));
    const size_t o_tok     = carve(pairs * sizeof(int32_t));
    const size_t o_sidx    = carve(pairs * sizeof(int32_t));
    const size_t o_segs_gu = carve(static_cast<size_t>(max_nseg_) * sizeof(tf_fitq::Seg));
    const size_t o_segs_dn = carve(static_cast<size_t>(max_nseg_) * sizeof(tf_fitq::Seg));
    const size_t o_codes_gu = carve(align_up(static_cast<size_t>(max_nseg_), 16));
    const size_t o_codes_dn = carve(align_up(static_cast<size_t>(max_nseg_), 16));
    const size_t o_live    = carve(16);
    const size_t o_ks_acc  = carve(kKsSlots * 16u * 128u * sizeof(int32_t));
    const size_t o_ks_cnt  = carve(kKsSlots * sizeof(uint32_t));

    if (!ck(cudaMalloc(&work_, wpos), "cudaMalloc MoE work", err)) {
        unload();
        return false;
    }
    work_bytes_ = wpos;
    uint8_t* wb = static_cast<uint8_t*>(work_);
    d_x_bf16_  = reinterpret_cast<uint16_t*>(wb + o_xbf16);
    d_xin_     = reinterpret_cast<int8_t*>(wb + o_xin);
    d_amax_in_ = reinterpret_cast<float*>(wb + o_amax_in);
    d_sum_in_  = reinterpret_cast<int32_t*>(wb + o_sum_in);
    d_hgu_     = reinterpret_cast<uint16_t*>(wb + o_hgu);
    d_xdn_     = reinterpret_cast<int8_t*>(wb + o_xdn);
    d_amax_dn_ = reinterpret_cast<float*>(wb + o_amax_dn);
    d_sum_dn_  = reinterpret_cast<int32_t*>(wb + o_sum_dn);
    d_members_ = reinterpret_cast<int32_t*>(wb + o_members);
    d_tok_     = reinterpret_cast<int32_t*>(wb + o_tok);
    d_sidx_    = reinterpret_cast<int32_t*>(wb + o_sidx);
    d_segs_gu_ = wb + o_segs_gu;
    d_segs_dn_ = wb + o_segs_dn;
    d_codes_gu_ = wb + o_codes_gu;
    d_codes_dn_ = wb + o_codes_dn;
    d_live_    = reinterpret_cast<int32_t*>(wb + o_live);
    d_ks_acc_  = reinterpret_cast<int32_t*>(wb + o_ks_acc);
    d_ks_cnt_  = reinterpret_cast<uint32_t*>(wb + o_ks_cnt);
    // Symbolic non-null base pointer for gpre4_tok16_seg SCATTER=true first-index recovery
    d_hdn_base_ = reinterpret_cast<uint16_t*>(wb);

    if (!ck(cudaMemset(d_ks_cnt_, 0, kKsSlots * sizeof(uint32_t)), "memset ks_cnt", err)) {
        unload();
        return false;
    }
    u1f_max_ctas_ = fitq_detail::query_moe_u1f_max_ctas(sms_);
    return true;
}

namespace { thread_local const float* g_moe_x_f32 = nullptr; }

void FitqMoeStore::run_bf16(int layer, int T, const uint16_t* x_bf16, const int32_t* ids,
                            float* parts_out, void* stream) const {
    if (T <= 0 || !loaded()) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const LayerDesc& ld = layers_[static_cast<size_t>(layer)];

    const int gu_n = 2 * width_;
    const int gu_k = dims_;
    const int dn_n = dims_;
    const int dn_k = width_;
    const int gu_n128 = static_cast<int>(strata::core::fitq_rows128(static_cast<uint32_t>(gu_n)));
    const int dn_n128 = static_cast<int>(strata::core::fitq_rows128(static_cast<uint32_t>(dn_n)));
    const int ld_in = static_cast<int>(strata::core::fitq_row_pitch(static_cast<uint32_t>(gu_k)));
    const int ld_dn = static_cast<int>(strata::core::fitq_row_pitch(static_cast<uint32_t>(dn_k)));

    ::MoeMix mx_gu{};
    mx_gu.of = reinterpret_cast<const uint8_t*>(ld.gu_of);
    mx_gu.n = ld.ngu;
    for (int i = 0; i < ld.ngu; ++i) mx_gu.code[i] = ld.gu_codes[i];

    ::MoeMix mx_dn{};
    mx_dn.of = reinterpret_cast<const uint8_t*>(ld.dn_of);
    mx_dn.n = ld.ndn;
    for (int i = 0; i < ld.ndn; ++i) mx_dn.code[i] = ld.dn_codes[i];

    tf_fitq::MoeSide gu{};
    gu.w = reinterpret_cast<const tf_fitq::MoeW*>(ld.gu_w);
    gu.n = gu_n;
    gu.kt = (gu_k + 63) / 64;
    gu.n128 = gu_n128;
    gu.xq = d_xin_;
    gu.ldx = ld_in;
    gu.xamax = d_amax_in_;
    gu.xsum = d_sum_in_;
    gu.out = d_hgu_;
    gu.ldo = gu_n;
    gu.acc = d_ks_acc_;
    gu.cnt = d_ks_cnt_;
    gu.segs = static_cast<tf_fitq::Seg*>(d_segs_gu_);

    tf_fitq::MoeSide dn{};
    dn.w = reinterpret_cast<const tf_fitq::MoeW*>(ld.dn_w);
    dn.n = dn_n;
    dn.kt = (dn_k + 63) / 64;
    dn.n128 = dn_n128;
    dn.xq = d_xdn_;
    dn.ldx = ld_dn;
    dn.xamax = d_amax_dn_;
    dn.xsum = d_sum_dn_;
    dn.out = d_hdn_base_;
    dn.ldo = dn_n;
    dn.acc = d_ks_acc_;
    dn.cnt = d_ks_cnt_;
    dn.segs = static_cast<tf_fitq::Seg*>(d_segs_dn_);

    for (int t0 = 0; t0 < T; t0 += max_chunk_) {
        const int m = std::min(max_chunk_, T - t0);
        const uint16_t* x_ptr = x_bf16 + static_cast<size_t>(t0) * static_cast<size_t>(dims_);
        const int32_t* p_ids = ids + static_cast<size_t>(t0) * static_cast<size_t>(topk_);
        float* y_ptr = parts_out + static_cast<size_t>(t0) * static_cast<size_t>(topk_) * static_cast<size_t>(dims_);

        const int npairs = m * topk_;
        // Select MoE prefill segment size: TOK=16 (decode/small verify), TOK=64 (Pre4W3), TOK=128 (Pre8W3)
        static const int env_seg = []() -> int {
            const char* e = std::getenv("STRATA_FITQ_MOE_SEG");
            if (!e || !e[0]) return 0; // auto
            const int v = std::atoi(e);
            return (v == 16 || v == 64 || v == 128) ? v : 0;
        }();
        bool has_plain8 = false;
        for (int i = 0; i < ld.ngu; ++i) if (ld.gu_codes[i] > 6) has_plain8 = true;
        for (int i = 0; i < ld.ndn; ++i) if (ld.dn_codes[i] > 6) has_plain8 = true;
        int seg_tok = 16;
        if (!has_plain8 && m >= 64) {
            if (env_seg == 16) seg_tok = 16;
            else if (env_seg == 64) seg_tok = 64;
            else if (env_seg == 128) seg_tok = 128;
            else seg_tok = 64;
        }
        const int nseg = std::min(npairs, n_experts_ + 1) + npairs / seg_tok;

        tf_fitq::MoePlan p{};
        p.items = nullptr;
        p.counts = nullptr;
        p.members = d_members_;
        p.nitems = nseg;
        p.slots = topk_;
        p.experts = n_experts_;
        p.tok = d_tok_;
        p.sidx = d_sidx_;
        p.picks = p_ids;
        p.npairs = npairs;

        static const int env_u1f_max_t = []() -> int {
            const char* e = std::getenv("STRATA_FITQ_U1F");
            if (!e || !e[0]) return 2;  // default T=2 on sm_86 (T=8 grouped planrot+pre4_t16 reuses expert weights and is +5.0% faster on RTX 3090; set =8 or =16 to opt in)
            const int v = std::atoi(e);
            if (v <= 0) return 0;
            if (v == 1) return 8;
            return std::min(v, 16);
        }();
        static const bool env_planrot = []() -> bool {
            const char* e = std::getenv("STRATA_FITQ_PLANROT");
            return !e || !e[0] || std::atoi(e) != 0;
        }();
        const int u1f_max_t = (override_u1f_max_t_ >= 0) ? override_u1f_max_t_ : env_u1f_max_t;
        const bool planrot_on = (override_planrot_ >= 0) ? (override_planrot_ != 0) : env_planrot;
        const float* x_f32_ptr = (g_moe_x_f32 != nullptr && dims_ == 2048)
                                     ? (g_moe_x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(dims_))
                                     : nullptr;

        // Compute power-of-2 CTAs-per-pair for u1f strictly within resident GPU CTA capacity (deadlock-free).
        int u1f_tpp = 0;
        if (m >= 2 && m <= u1f_max_t && topk_ == 8 && dims_ == 2048 && width_ == 512 &&
            n_experts_ <= 256 && u1f_max_ctas_ >= npairs) {
            for (int cand : {8, 4, 2, 1}) {
                if (npairs * cand <= u1f_max_ctas_) { u1f_tpp = cand; break; }
            }
        }

        if (m == 1 && topk_ == 8 && dims_ == 2048 && width_ == 512 && sms_ * 2 >= 128) {
            fitq_detail::launch_moe_u1_2phase_128(
                p, gu, dn, y_ptr, dims_, mx_gu, mx_dn, x_ptr,
                reinterpret_cast<const uint32_t*>(ld.gu_signs),
                reinterpret_cast<const uint32_t*>(ld.dn_signs), ld.dn_sstride,
                topk_, ld.single_gu, ld.single_dn, ld.dn_rot_in, cs);
        } else if (u1f_tpp > 0) {
            fitq_detail::launch_moe_u1f(
                npairs * u1f_tpp, p, gu, dn, mx_gu, mx_dn, x_ptr, x_f32_ptr,
                reinterpret_cast<const uint32_t*>(ld.gu_signs),
                reinterpret_cast<const uint32_t*>(ld.dn_signs), ld.dn_sstride,
                topk_, ld.single_gu, ld.single_dn, ld.dn_rot_in, u1f_tpp,
                y_ptr, dims_, cs);
        } else {
            if (seg_tok == 16 && planrot_on && dims_ == 2048 && n_experts_ <= 256) {
                fitq_detail::launch_moe_planrot_t16_fast(
                    m, p, gu, dn, mx_gu, mx_dn, ld.single_gu, ld.single_dn,
                    d_codes_gu_, d_codes_dn_, d_live_, x_ptr, x_f32_ptr,
                    reinterpret_cast<const uint32_t*>(ld.gu_signs), cs);
            } else {
                if (seg_tok == 16) {
                    fitq_detail::launch_moe_selfplan_t16_fast(
                        p, gu, dn, mx_gu, mx_dn, ld.single_gu, ld.single_dn,
                        d_codes_gu_, d_codes_dn_, d_live_, cs);
                } else {
                    fitq_detail::launch_moe_selfplan_seg_fast(
                        p, gu, dn, mx_gu, mx_dn, ld.single_gu, ld.single_dn,
                        d_codes_gu_, d_codes_dn_, d_live_, seg_tok, cs);
                }

                if (x_f32_ptr != nullptr) {
                    fitq_rot_2048_f32(
                        m, x_f32_ptr,
                        reinterpret_cast<const uint32_t*>(ld.gu_signs),
                        d_xin_, ld_in, d_amax_in_, d_sum_in_, cs);
                } else {
                    fitq_detail::launch_rot_2048_16(
                        m, x_ptr, dims_, dims_,
                        reinterpret_cast<const uint32_t*>(ld.gu_signs),
                        d_xin_, ld_in, d_amax_in_, d_sum_in_, cs);
                }
            }

            const int gu_per_u = gu_n128 / 128;
            if (seg_tok == 128) {
                fitq_detail::launch_moe_pre8_t128_rf(
                    nseg * gu_per_u, static_cast<const tf_fitq::Seg*>(d_segs_gu_),
                    d_codes_gu_, d_live_, gu_per_u, cs);
            } else if (seg_tok == 64) {
                fitq_detail::launch_moe_pre4_t64_rf(
                    nseg * gu_per_u, static_cast<const tf_fitq::Seg*>(d_segs_gu_),
                    d_codes_gu_, d_live_, gu_per_u, cs);
            } else {
                fitq_detail::launch_moe_pre4_t16_rf(
                    nseg * gu_per_u, static_cast<const tf_fitq::Seg*>(d_segs_gu_),
                    d_codes_gu_, d_live_, gu_per_u, cs);
            }

            if (ld.dn_rot_in == 512) {
                fitq_detail::launch_moe_act_r512_fast(
                    npairs, reinterpret_cast<const __nv_bfloat16*>(d_hgu_), gu_n,
                    reinterpret_cast<const uint32_t*>(ld.dn_signs), d_sidx_, ld.dn_sstride,
                    d_xdn_, ld_dn, d_amax_dn_, d_sum_dn_, cs);
            } else {
                fitq_detail::launch_moe_act_r256_fast(
                    npairs, reinterpret_cast<const __nv_bfloat16*>(d_hgu_), gu_n,
                    reinterpret_cast<const uint32_t*>(ld.dn_signs), d_sidx_, ld.dn_sstride,
                    d_xdn_, ld_dn, d_amax_dn_, d_sum_dn_, cs);
            }

            const int dn_per_u = dn_n128 / 128;
            if (seg_tok == 128) {
                fitq_detail::launch_moe_pre8_t128_out(
                    nseg * dn_per_u, static_cast<const tf_fitq::Seg*>(d_segs_dn_),
                    d_codes_dn_, d_live_, dn_per_u, y_ptr, dims_, d_members_, d_hdn_base_, cs);
            } else if (seg_tok == 64) {
                fitq_detail::launch_moe_pre4_t64_out(
                    nseg * dn_per_u, static_cast<const tf_fitq::Seg*>(d_segs_dn_),
                    d_codes_dn_, d_live_, dn_per_u, y_ptr, dims_, d_members_, d_hdn_base_, cs);
            } else {
                fitq_detail::launch_moe_pre4_t16_out(
                    nseg * dn_per_u, static_cast<const tf_fitq::Seg*>(d_segs_dn_),
                    d_codes_dn_, d_live_, dn_per_u, y_ptr, dims_, d_members_, d_hdn_base_, cs);
            }
        }
    }
}

void FitqMoeStore::run_decode(int layer, int T, const float* x_f32, const int32_t* ids,
                              float* parts_out, void* stream) const {
    if (T <= 0 || !loaded()) return;
    // Process in chunks <= max_chunk_ so d_x_bf16_ never overflows
    for (int t0 = 0; t0 < T; t0 += max_chunk_) {
        const int m = std::min(max_chunk_, T - t0);
        if (m >= 2 && dims_ == 2048) {
            g_moe_x_f32 = x_f32 + static_cast<size_t>(t0) * dims_;
            run_bf16(layer, m, d_x_bf16_, ids + static_cast<size_t>(t0) * topk_,
                     parts_out + static_cast<size_t>(t0) * topk_ * dims_, stream);
            g_moe_x_f32 = nullptr;
        } else {
            fitq_f32_to_bf16(x_f32 + static_cast<size_t>(t0) * dims_, d_x_bf16_,
                             static_cast<int64_t>(m) * dims_, stream);
            run_bf16(layer, m, d_x_bf16_, ids + static_cast<size_t>(t0) * topk_,
                     parts_out + static_cast<size_t>(t0) * topk_ * dims_, stream);
        }
    }
}

void FitqMoeStore::run_prefill(int layer, int M, const uint16_t* x_bf16, const int32_t* ids,
                               float* dm_out, int32_t* slot_dev, void* stream) const {
    if (M <= 0 || !loaded()) return;
    if (slot_dev != nullptr) {
        const int npairs = M * topk_;
        const int grid = (npairs + 255) / 256;
        k_fill_identity<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(slot_dev, npairs);
    }
    run_bf16(layer, M, x_bf16, ids, dm_out, stream);
}

void FitqMoeStore::run_prefill_f32(int layer, int M, const float* x_f32, const int32_t* ids,
                                   float* dm_out, int32_t* slot_dev, void* stream) const {
    if (M <= 0 || !loaded()) return;
    if (slot_dev != nullptr) {
        const int npairs = M * topk_;
        const int grid = (npairs + 255) / 256;
        k_fill_identity<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(slot_dev, npairs);
    }
    run_decode(layer, M, x_f32, ids, dm_out, stream);
}

}  // namespace strata::kernels
