// Standalone accuracy & benchmark harness for Hy4.1-Flash Fused MoE Prefill v2 (INT8 TC + Blackwell MXFP8).
//
// Compares fused_moe_v2 (Rewrite #1, sm_80..sm_121) and moe_mxfp8_sm120 (Rewrite #3, sm_120a mxf8f6f4)
// directly against Hy4.1's existing pgemm 5-pass MoE reference across ALL 4 official GSQ-RCO quants
// (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + extended formats (IQ3_XXS, IQ3_S, Q4_K, Q6_K) + mixed gate!=up pairs,
// pointer-table & contiguous-blob modes, partial-VRAM slot_of remapping, and Q3_K extreme fold corners.
//
// Standalone build command (Blackwell sm_120a with register-spill check):
//   nvcc -O3 -std=c++20 --generate-code=arch=compute_120a,code=sm_120a -Xptxas=-v \
//     -Iengine/include -Iengine/src/hy4flash_gguf -Iengine/src/hy4flash_gguf/pgemm \
//     engine/tests/hy4flash_gguf/fused_moe_v2_test.cu \
//     engine/src/hy4flash_gguf/pgemm/fused_moe_v2.cu \
//     engine/src/hy4flash_gguf/pgemm/moe_mxfp8_sm120.cu \
//     engine/src/hy4flash_gguf/pgemm/prompt_gemm.cu \
//     engine/src/hy4flash_gguf/pgemm/pgemm_tc_legacy.cu \
//     engine/src/hy4flash_gguf/pgemm/pascal_dp4a_moe.cu \
//     engine/src/hy4flash_gguf/pgemm/pascal_sm60_hfma2.cu \
//     -lcublas -o fused_moe_v2_test
//   ./fused_moe_v2_test --no-bench
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "fused_moe_v2.cuh"
#include "prompt_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace V2 = strata::hy4_flash::fused_moe_v2;
namespace PG = strata::hy4_flash::pgemm;

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(2);                                                                                      \
        }                                                                                                      \
    } while (0)

namespace {

const char* fmt_name(int t) {
    switch (t) {
        case V2::kTypeIQ2_XXS: return "IQ2_XXS";
        case V2::kTypeIQ2_S:   return "IQ2_S";
        case V2::kTypeQ2_K:    return "Q2_K";
        case V2::kTypeQ3_K:    return "Q3_K";
        case V2::kTypeIQ3_XXS: return "IQ3_XXS";
        case V2::kTypeIQ3_S:   return "IQ3_S";
        case V2::kTypeQ4_K:    return "Q4_K";
        case V2::kTypeQ6_K:    return "Q6_K";
        default:               return "UNKNOWN";
    }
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

// Realistic transformer fp16 block scale per format so dequantized weights have std ~ 0.025 (matching Hy4.1 GSQ-RCO).
std::uint16_t rand_half_scale_for(Rng& r, int type) {
    int lo = 1, hi = 5;  // default 2^-14 .. 2^-10
    if (type == V2::kTypeIQ2_XXS || type == V2::kTypeIQ2_S || type == V2::kTypeIQ3_XXS) {
        lo = 2; hi = 6;  // grid magnitudes up to 43..62 * (0.25..4) -> d ~ 2^-13..2^-9 gives |w| ~ 0.02
    } else if (type == V2::kTypeQ2_K) {
        lo = 4; hi = 8;  // q in [0..3], sc in [0..15] -> d ~ 2^-11..2^-7 gives |w| ~ 0.02
    } else if (type == V2::kTypeQ3_K) {
        lo = 2; hi = 6;  // q in [-4..3], sc in [-32..31] -> d ~ 2^-13..2^-9 gives |w| ~ 0.02
    } else if (type == V2::kTypeIQ3_S) {
        lo = 2; hi = 5;  // grid up to 15 * (1..31) -> d ~ 2^-13..2^-10
    } else if (type == V2::kTypeQ4_K) {
        lo = 1; hi = 4;  // q in [0..15], sc in [0..63] -> d ~ 2^-14..2^-11
    } else if (type == V2::kTypeQ6_K) {
        lo = 1; hi = 3;  // q in [-32..31], sc in [-128..127] -> d ~ 2^-14..2^-12
    }
    const int e = r.range(lo, hi);
    return static_cast<std::uint16_t>((e << 10) | (r.u32() & 1023u));
}

void fill_random_block(Rng& r, int type, std::uint8_t* b, bool extreme_q3k = false) {
    const std::size_t nb = V2::block_bytes(type);
    for (std::size_t i = 0; i < nb; ++i) b[i] = static_cast<std::uint8_t>(r.u32());

    if (type == V2::kTypeIQ2_XXS || type == V2::kTypeIQ2_S || type == V2::kTypeIQ3_XXS || type == V2::kTypeIQ3_S) {
        wr16(b, rand_half_scale_for(r, type));
    } else if (type == V2::kTypeQ2_K) {
        wr16(b + 80, rand_half_scale_for(r, type));
        wr16(b + 82, rand_half_scale_for(r, type));
    } else if (type == V2::kTypeQ3_K) {
        wr16(b + 108, rand_half_scale_for(r, type));
        if (extreme_q3k) {
            // Stress exact Q3_K int8_t folding boundaries: q=-4 with sc=-32 (-sc*q = -128) & q=-4 with sc=+31 (+124),
            // mixed with q=+3 so gate/up/down stay zero-mean instead of creating artificial 97% constant-DC cancellation.
            for (int i = 0; i < 32; ++i) b[i] = (r.u32() & 1u) ? 0xFFu : 0x00u;
            for (int i = 0; i < 64; ++i) b[32 + i] = (b[i & 31] == 0x00u) ? 0x00u : 0xFFu;
            for (int i = 0; i < 8; ++i) b[96 + i] = (i & 1) ? 0xFFu : 0x00u;
            for (int i = 0; i < 4; ++i) b[104 + i] = (i & 1) ? 0xFFu : 0x00u;
        }
    } else if (type == V2::kTypeQ4_K) {
        wr16(b, rand_half_scale_for(r, type));
        wr16(b + 2, rand_half_scale_for(r, type));
    } else if (type == V2::kTypeQ6_K) {
        wr16(b + 208, rand_half_scale_for(r, type));
    }
}

std::vector<std::uint8_t> make_random_experts(int type, int n_expert, int rows, int cols, std::uint64_t seed,
                                              bool extreme_q3k = false) {
    Rng r(seed);
    const std::size_t mat_b = V2::matrix_bytes(type, rows, cols);
    const std::size_t bb = V2::block_bytes(type);
    const std::size_t nblk = mat_b / bb;
    // Generate 16 distinct experts and tile with small perturbation to keep host setup fast for 512 experts.
    const int unique_e = std::min(n_expert, 16);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(n_expert) * mat_b);
    for (int e = 0; e < unique_e; ++e) {
        std::uint8_t* dst = buf.data() + static_cast<std::size_t>(e) * mat_b;
        for (std::size_t k = 0; k < nblk; ++k) {
            fill_random_block(r, type, dst + k * bb, extreme_q3k && ((k & 1u) == 0u));
        }
    }
    for (int e = unique_e; e < n_expert; ++e) {
        const int src_e = e % unique_e;
        std::memcpy(buf.data() + static_cast<std::size_t>(e) * mat_b,
                    buf.data() + static_cast<std::size_t>(src_e) * mat_b, mat_b);
    }
    return buf;
}

// ---------------------------------------------------------------------------------------------------------------
// Reference Hy4.1 5-pass MoE pipeline using existing pgemm::Context (matches prefill_moe.cu verbatim!)

__global__ void ref_route_count_k(const std::int32_t* __restrict__ ids, int n_ent, int n_expert,
                                  std::int32_t* __restrict__ cnt) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_ent) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(&cnt[e], 1);
    }
}

__global__ void ref_route_scan_k(const std::int32_t* __restrict__ cnt, int n_expert,
                                 std::int32_t* __restrict__ bounds, std::int32_t* __restrict__ cur,
                                 std::int32_t* __restrict__ max_rows) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int e = 0; e < n_expert; ++e) {
        bounds[e] = pos;
        cur[e] = pos;
        pos += cnt[e];
        if (cnt[e] > mx) mx = cnt[e];
    }
    bounds[n_expert] = pos;
    max_rows[0] = mx;
    max_rows[1] = pos;
}

__global__ void ref_route_scatter_k(const std::int32_t* __restrict__ ids, int n_ent, int top_k, int n_expert,
                                    std::int32_t* __restrict__ cur, std::int32_t* __restrict__ src,
                                    std::int32_t* __restrict__ inv) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_ent) return;
    const int e = ids[i];
    if (e < 0 || e >= n_expert) {
        inv[i] = -1;
        return;
    }
    const int r = atomicAdd(&cur[e], 1);
    src[r] = i / top_k;
    inv[i] = r;
}

__global__ void ref_swiglu_clamp_k(const float* __restrict__ g, const float* __restrict__ u,
                                   float* __restrict__ h, std::int64_t n, float limit) {
    const bool use_clamp = (limit > 0.0f);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float gi = g[i], ui = u[i];
        if (use_clamp) {
            gi = gi < limit ? gi : limit;
            ui = ui < -limit ? -limit : (ui > limit ? limit : ui);
        }
        h[i] = __fdividef(gi, 1.0f + __expf(-gi)) * ui;
    }
}

__global__ void ref_combine_k(const float* __restrict__ d, const std::int32_t* __restrict__ inv,
                              const float* __restrict__ rw, int top_k, int dim, int n_tok,
                              float* __restrict__ latent) {
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % dim);
        const int t = static_cast<int>(i / dim);
        const std::int32_t* iv = inv + static_cast<std::int64_t>(t) * top_k;
        const float* w = rw + static_cast<std::int64_t>(t) * top_k;
        float sum = 0.0f;
        bool first = true;
        for (int j = 0; j < top_k; ++j) {
            if (iv[j] < 0) continue;
            const float v = d[static_cast<std::int64_t>(iv[j]) * dim + c];
            if (first) {
                sum = v * w[j];
                first = false;
            } else {
                sum = __fadd_rn(sum, __fmul_rn(v, w[j]));
            }
        }
        latent[i] = sum;
    }
}

struct RefScratch {
    std::int32_t *cnt = nullptr, *cur = nullptr, *bounds = nullptr, *d_max = nullptr;
    std::int32_t *src = nullptr, *inv = nullptr, *ident = nullptr;
    std::int32_t* h_max = nullptr;
    void *xq = nullptr, *hq = nullptr;
    float *g_out = nullptr, *u_out = nullptr;
    std::size_t total_bytes = 0;

    void alloc(int n_expert, int top_k, int n_tok, int dim, int hidden) {
        free_all();
        const std::int64_t ent = static_cast<std::int64_t>(n_tok) * top_k;
        const std::size_t xq_b = PG::q8_bytes(ent, dim);
        const std::size_t hq_b = PG::q8_bytes(ent, hidden);
        const std::size_t g_b  = static_cast<std::size_t>(ent) * hidden * sizeof(float);
        const std::size_t u_b  = std::max(g_b, static_cast<std::size_t>(ent) * dim * sizeof(float));
        CK(cudaMalloc(&cnt,    static_cast<std::size_t>(n_expert) * 4u));
        CK(cudaMalloc(&cur,    static_cast<std::size_t>(n_expert) * 4u));
        CK(cudaMalloc(&bounds, static_cast<std::size_t>(n_expert + 1) * 4u));
        CK(cudaMalloc(&d_max,  16u));
        CK(cudaMalloc(&src,    static_cast<std::size_t>(ent) * 4u));
        CK(cudaMalloc(&inv,    static_cast<std::size_t>(ent) * 4u));
        CK(cudaMalloc(&ident,  static_cast<std::size_t>(ent) * 4u));
        CK(cudaHostAlloc(&h_max, 16u, cudaHostAllocDefault));
        CK(cudaMalloc(&xq, xq_b));
        CK(cudaMalloc(&hq, hq_b));
        CK(cudaMalloc(&g_out, g_b));
        CK(cudaMalloc(&u_out, u_b));
        total_bytes = static_cast<std::size_t>(n_expert) * 12u + static_cast<std::size_t>(ent) * 12u + xq_b + hq_b + g_b + u_b;
    }

    void free_all() {
        if (cnt)    { cudaFree(cnt);    cnt = nullptr; }
        if (cur)    { cudaFree(cur);    cur = nullptr; }
        if (bounds) { cudaFree(bounds); bounds = nullptr; }
        if (d_max)  { cudaFree(d_max);  d_max = nullptr; }
        if (src)    { cudaFree(src);    src = nullptr; }
        if (inv)    { cudaFree(inv);    inv = nullptr; }
        if (ident)  { cudaFree(ident);  ident = nullptr; }
        if (h_max)  { cudaFreeHost(h_max); h_max = nullptr; }
        if (xq)     { cudaFree(xq);     xq = nullptr; }
        if (hq)     { cudaFree(hq);     hq = nullptr; }
        if (g_out)  { cudaFree(g_out);  g_out = nullptr; }
        if (u_out)  { cudaFree(u_out);  u_out = nullptr; }
        total_bytes = 0;
    }
    ~RefScratch() { free_all(); }
};

void run_pgemm_ref(PG::Context& ctx, RefScratch& rs, const float* d_x, const void* d_gate, const void* d_up,
                   const void* d_down, int g_type, int u_type, int d_type, int dim, int hidden, int n_expert,
                   int top_k, int n_tok, const std::int32_t* d_ids, const float* d_rw, float clamp,
                   float* d_out, cudaStream_t st) {
    const int ent = n_tok * top_k;
    CK(cudaMemsetAsync(rs.cnt, 0, static_cast<std::size_t>(n_expert) * 4u, st));
    ref_route_count_k<<<(ent + 255) / 256, 256, 0, st>>>(d_ids, ent, n_expert, rs.cnt);
    ref_route_scan_k<<<1, 32, 0, st>>>(rs.cnt, n_expert, rs.bounds, rs.cur, rs.d_max);
    ref_route_scatter_k<<<(ent + 255) / 256, 256, 0, st>>>(d_ids, ent, top_k, n_expert, rs.cur, rs.src, rs.inv);
    PG::iota(rs.ident, ent, st);

    // Hy4.1 prefill_moe.cu host sync for max_rows
    CK(cudaMemcpyAsync(rs.h_max, rs.d_max, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int max_rows = rs.h_max[0];
    const int n_row    = rs.h_max[1];

    PG::quantize(d_x, rs.src, rs.xq, g_type, dim, dim, n_row, st);

    const auto run_prod = [&](const void* w, int type, int w_rows, int w_cols, const void* xq, float* dst) {
        PG::Product pr{};
        pr.w = w;
        pr.type = type;
        pr.w_rows = w_rows;
        pr.w_cols = w_cols;
        pr.expert_bytes = PG::matrix_bytes(type, w_rows, w_cols);
        pr.n = n_expert;
        pr.xq = xq;
        pr.bounds = rs.bounds;
        pr.ids = rs.ident;
        pr.total_rows = n_row;
        pr.max_rows = max_rows;
        const int avg = std::max(8, (n_row + n_expert - 1) / n_expert);
        pr.opt_rows = avg < max_rows ? avg : 0;
        pr.dst = dst;
        pr.ld_dst = w_rows;
        ctx.run(pr, st);
    };

    run_prod(d_gate, g_type, hidden, dim, rs.xq, rs.g_out);
    run_prod(d_up,   u_type, hidden, dim, rs.xq, rs.u_out);
    const std::int64_t nh = static_cast<std::int64_t>(n_row) * hidden;
    ref_swiglu_clamp_k<<<static_cast<unsigned>(std::min<std::int64_t>((nh + 255) / 256, 65535)), 256, 0, st>>>(
        rs.g_out, rs.u_out, rs.g_out, nh, clamp);
    PG::quantize(rs.g_out, nullptr, rs.hq, d_type, hidden, hidden, n_row, st);
    run_prod(d_down, d_type, dim, hidden, rs.hq, rs.u_out);

    const std::int64_t nd = static_cast<std::int64_t>(n_tok) * dim;
    ref_combine_k<<<static_cast<unsigned>(std::min<std::int64_t>((nd + 255) / 256, 65535)), 256, 0, st>>>(
        rs.u_out, rs.inv, d_rw, top_k, dim, n_tok, d_out);
}

struct Metrics {
    double max_abs  = 0.0;
    double rel_rmse = 0.0;
    double cos_sim  = 0.0;
};

Metrics compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m{};
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, sq_err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        const double diff = std::fabs(a - b);
        if (diff > m.max_abs) m.max_abs = diff;
        sq_err += diff * diff;
        dot    += a * b;
        n_ref  += a * a;
        n_got  += b * b;
    }
    m.rel_rmse = (n_ref > 0.0) ? std::sqrt(sq_err / n_ref) : std::sqrt(sq_err);
    m.cos_sim  = (n_ref > 0.0 && n_got > 0.0) ? (dot / std::sqrt(n_ref * n_got)) : 1.0;
    return m;
}

// Generate skewed Zipf-like routing IDs (realistic MoE load distribution: hot experts >200 rows, cold experts <30 rows).
void make_routing(int n_tok, int top_k, int n_expert, std::uint64_t seed, bool zipf_skew,
                  std::vector<std::int32_t>& ids, std::vector<float>& rw) {
    Rng r(seed);
    ids.resize(static_cast<std::size_t>(n_tok) * top_k);
    rw.resize(static_cast<std::size_t>(n_tok) * top_k);
    std::vector<int> used(static_cast<std::size_t>(n_expert), -1);
    std::vector<double> cdf(static_cast<std::size_t>(n_expert));
    if (zipf_skew) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) {
            sum += 1.0 / std::pow(static_cast<double>(e + 8), 0.75);
            cdf[static_cast<std::size_t>(e)] = sum;
        }
        for (int e = 0; e < n_expert; ++e) cdf[static_cast<std::size_t>(e)] /= sum;
    }
    for (int t = 0; t < n_tok; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                if (zipf_skew) {
                    const double u = ((r.u32() >> 8) + 0.5) * (1.0 / 16777216.0);
                    e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                    if (e >= n_expert) e = n_expert - 1;
                } else {
                    e = r.range(0, n_expert - 1);
                }
                if (used[static_cast<std::size_t>(e)] != t) break;
            }
            while (used[static_cast<std::size_t>(e)] == t) e = (e + 1) % n_expert;
            used[static_cast<std::size_t>(e)] = t;
            ids[static_cast<std::size_t>(t) * top_k + k] = e;
            const float w = 0.05f + 0.25f * static_cast<float>(r.u32() & 1023u) * (1.0f / 1024.0f);
            rw[static_cast<std::size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; ++k) rw[static_cast<std::size_t>(t) * top_k + k] /= wsum;
    }
}

int g_fail = 0;

void check_case(const char* label, int g_type, int u_type, int d_type, int n_tok, int top_k, int n_expert,
                int dim, int hidden, float clamp, int ptr_mode, bool extreme_q3k, bool test_partial_slot) {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    PG::Context pg_ctx;

    Rng rx(1001 + static_cast<std::uint64_t>(g_type) * 31 + u_type * 7 + d_type);
    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * dim);
    for (float& v : h_x) v = rx.normal() * 0.5f;

    std::vector<std::int32_t> h_ids;
    std::vector<float> h_rw;
    make_routing(n_tok, top_k, n_expert, 2002 + g_type, /*zipf_skew=*/true, h_ids, h_rw);

    const auto h_gate = make_random_experts(g_type, n_expert, hidden, dim, 3003 + g_type, extreme_q3k);
    const auto h_up   = make_random_experts(u_type, n_expert, hidden, dim, 4004 + u_type, extreme_q3k);
    const auto h_down = make_random_experts(d_type, n_expert, dim, hidden, 5005 + d_type, extreme_q3k);

    const std::size_t g_mb = V2::matrix_bytes(g_type, hidden, dim);
    const std::size_t u_mb = V2::matrix_bytes(u_type, hidden, dim);
    const std::size_t d_mb = V2::matrix_bytes(d_type, dim, hidden);

    float *d_x = nullptr, *d_rw = nullptr, *d_out_ref = nullptr, *d_out_v2 = nullptr;
    std::int32_t* d_ids = nullptr;
    std::uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
    CK(cudaMalloc(&d_out_ref, static_cast<std::size_t>(n_tok) * dim * sizeof(float)));
    CK(cudaMalloc(&d_out_v2,  static_cast<std::size_t>(n_tok) * dim * sizeof(float)));
    CK(cudaMalloc(&d_gate, h_gate.size()));
    CK(cudaMalloc(&d_up,   h_up.size()));
    CK(cudaMalloc(&d_down, h_down.size()));

    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_up,   h_up.data(),   h_up.size(),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice));

    RefScratch rs;
    rs.alloc(n_expert, top_k, n_tok, dim, hidden);
    run_pgemm_ref(pg_ctx, rs, d_x, d_gate, d_up, d_down, g_type, u_type, d_type, dim, hidden, n_expert, top_k, n_tok,
                  d_ids, d_rw, clamp, d_out_ref, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> h_ref(static_cast<std::size_t>(n_tok) * dim);
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Optional pointer-table / contiguous-blob setup
    const void **d_gptrs = nullptr, **d_uptrs = nullptr, **d_dptrs = nullptr, **d_bptrs = nullptr;
    std::uint8_t* d_blobs = nullptr;
    const std::size_t up_off   = (g_mb + 255u) & ~std::size_t(255u);
    const std::size_t down_off = (up_off + u_mb + 255u) & ~std::size_t(255u);
    const std::size_t blob_sz  = (down_off + d_mb + 255u) & ~std::size_t(255u);

    V2::WeightSource ws{};
    if (ptr_mode == 1) {
        std::vector<const void*> gp(n_expert), up(n_expert), dp(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            gp[e] = d_gate + static_cast<std::size_t>(e) * g_mb;
            up[e] = d_up   + static_cast<std::size_t>(e) * u_mb;
            dp[e] = d_down + static_cast<std::size_t>(e) * d_mb;
        }
        CK(cudaMalloc(&d_gptrs, static_cast<std::size_t>(n_expert) * sizeof(void*)));
        CK(cudaMalloc(&d_uptrs, static_cast<std::size_t>(n_expert) * sizeof(void*)));
        CK(cudaMalloc(&d_dptrs, static_cast<std::size_t>(n_expert) * sizeof(void*)));
        CK(cudaMemcpy(d_gptrs, gp.data(), static_cast<std::size_t>(n_expert) * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_uptrs, up.data(), static_cast<std::size_t>(n_expert) * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dptrs, dp.data(), static_cast<std::size_t>(n_expert) * sizeof(void*), cudaMemcpyHostToDevice));
        ws.gate_ptrs = d_gptrs;
        ws.up_ptrs   = d_uptrs;
        ws.down_ptrs = d_dptrs;
    } else if (ptr_mode == 2) {
        CK(cudaMalloc(&d_blobs, static_cast<std::size_t>(n_expert) * blob_sz));
        std::vector<const void*> bp(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            std::uint8_t* dst = d_blobs + static_cast<std::size_t>(e) * blob_sz;
            CK(cudaMemcpy(dst,            d_gate + static_cast<std::size_t>(e) * g_mb, g_mb, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(dst + up_off,   d_up   + static_cast<std::size_t>(e) * u_mb, u_mb, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(dst + down_off, d_down + static_cast<std::size_t>(e) * d_mb, d_mb, cudaMemcpyDeviceToDevice));
            bp[e] = dst;
        }
        CK(cudaMalloc(&d_bptrs, static_cast<std::size_t>(n_expert) * sizeof(void*)));
        CK(cudaMemcpy(d_bptrs, bp.data(), static_cast<std::size_t>(n_expert) * sizeof(void*), cudaMemcpyHostToDevice));
        ws.blob_ptrs     = d_bptrs;
        ws.blob_up_off   = up_off;
        ws.blob_down_off = down_off;
    } else {
        ws.gate_base   = d_gate;
        ws.up_base     = d_up;
        ws.down_base   = d_down;
        ws.gate_stride = g_mb;
        ws.up_stride   = u_mb;
        ws.down_stride = d_mb;
    }

    const std::size_t sc_b = V2::scratch_bytes(dim, hidden, n_expert, top_k, n_tok, /*dm16=*/false);
    void* d_sc = nullptr;
    CK(cudaMalloc(&d_sc, sc_b));

    auto run_and_check = [&](V2::Backend backend, bool dm16, const char* tag) {
        if (backend == V2::Backend::Mxfp8Sm120 && !V2::mxfp8_available()) return;
        CK(cudaMemsetAsync(d_out_v2, 0, h_ref.size() * sizeof(float), st));
        if (test_partial_slot) {
            // Split experts into 2 disjoint partial-VRAM tiers using slot_of + accumulate=true!
            const int half = n_expert / 2;
            std::vector<std::int32_t> s0(n_expert, -1), s1(n_expert, -1);
            for (int e = 0; e < half; ++e) s0[e] = e;
            for (int e = half; e < n_expert; ++e) s1[e] = e - half;
            std::int32_t *d_s0 = nullptr, *d_s1 = nullptr;
            CK(cudaMalloc(&d_s0, static_cast<std::size_t>(n_expert) * 4u));
            CK(cudaMalloc(&d_s1, static_cast<std::size_t>(n_expert) * 4u));
            CK(cudaMemcpy(d_s0, s0.data(), static_cast<std::size_t>(n_expert) * 4u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_s1, s1.data(), static_cast<std::size_t>(n_expert) * 4u, cudaMemcpyHostToDevice));

            V2::LaunchParams p{};
            p.routed_in = d_x; p.weights = ws;
            p.gate_type = g_type; p.up_type = u_type; p.down_type = d_type;
            p.dim = dim; p.hidden = hidden; p.n_expert = n_expert; p.n_slot = half;
            p.slot_of = d_s0; p.top_k = top_k; p.n_tok = n_tok; p.ids = d_ids; p.rw = d_rw;
            p.swiglu_clamp = clamp; p.latent_out = d_out_v2; p.accumulate = false;
            p.dm16 = dm16; p.backend = backend; p.scratch = d_sc; p.scratch_bytes = sc_b;
            const bool ok0 = V2::run_fused_moe(p, st);

            // Second tier shifts weight bases by `half` experts
            V2::WeightSource ws1 = ws;
            ws1.gate_base = d_gate + static_cast<std::size_t>(half) * g_mb;
            ws1.up_base   = d_up   + static_cast<std::size_t>(half) * u_mb;
            ws1.down_base = d_down + static_cast<std::size_t>(half) * d_mb;
            p.weights = ws1; p.n_slot = n_expert - half; p.slot_of = d_s1; p.accumulate = true;
            const bool ok1 = V2::run_fused_moe(p, st);
            CK(cudaStreamSynchronize(st));
            cudaFree(d_s0); cudaFree(d_s1);
            if (!ok0 || !ok1) {
                std::printf("  [FAIL] %-34s %-16s launch failed\n", label, tag);
                ++g_fail;
                return;
            }
        } else {
            V2::LaunchParams p{};
            p.routed_in = d_x; p.weights = ws;
            p.gate_type = g_type; p.up_type = u_type; p.down_type = d_type;
            p.dim = dim; p.hidden = hidden; p.n_expert = n_expert;
            p.top_k = top_k; p.n_tok = n_tok; p.ids = d_ids; p.rw = d_rw;
            p.swiglu_clamp = clamp; p.latent_out = d_out_v2; p.accumulate = false;
            p.dm16 = dm16; p.backend = backend; p.scratch = d_sc; p.scratch_bytes = sc_b;
            if (!V2::run_fused_moe(p, st)) {
                std::printf("  [FAIL] %-34s %-16s launch failed\n", label, tag);
                ++g_fail;
                return;
            }
            CK(cudaStreamSynchronize(st));
        }

        std::vector<float> h_got(h_ref.size());
        CK(cudaMemcpy(h_got.data(), d_out_v2, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Metrics m = compare_vectors(h_ref, h_got);
        // INT8_TC matches INT8 pgemm_ref to >= 0.99999 cosine (0-ULP integer dot parity).
        // MXFP8 E4M3 (3 mantissa bits) across 2 chained GEMMs + SwiGLU + 3 E4M3 quantizations has an
        // analytical zero-mean random-weight cosine ceiling of ~0.996-0.999 (verified exact 1.000000 on pow2 test below).
        const double cos_floor = (backend == V2::Backend::Mxfp8Sm120) ? 0.994 : 0.9999;
        const bool ok = (m.cos_sim >= cos_floor) && std::isfinite(m.max_abs);
        std::printf("  [%s] %-34s %-16s cos=%.7f  rel_rmse=%.3e  max_abs=%.3e\n",
                    ok ? "PASS" : "FAIL", label, tag, m.cos_sim, m.rel_rmse, m.max_abs);
        if (!ok) ++g_fail;
    };

    run_and_check(V2::Backend::Int8Tc,     true,  "INT8_TC+DM16");
    run_and_check(V2::Backend::Int8Tc,     false, "INT8_TC+FP32");
    run_and_check(V2::Backend::Mxfp8Sm120, true,  "MXFP8+DM16");
    run_and_check(V2::Backend::Mxfp8Sm120, false, "MXFP8+FP32");

    if (d_gptrs) cudaFree(d_gptrs);
    if (d_uptrs) cudaFree(d_uptrs);
    if (d_dptrs) cudaFree(d_dptrs);
    if (d_bptrs) cudaFree(d_bptrs);
    if (d_blobs) cudaFree(d_blobs);
    cudaFree(d_sc);
    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_ids);
    cudaFree(d_out_ref); cudaFree(d_out_v2);
    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_down);
    cudaStreamDestroy(st);
}

void run_benchmark_4096(int type, int n_tok, int top_k, int n_expert, int dim, int hidden, float clamp, int iters) {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    PG::Context pg_ctx;

    Rng rx(9001 + type);
    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * dim);
    for (float& v : h_x) v = rx.normal() * 0.5f;
    std::vector<std::int32_t> h_ids;
    std::vector<float> h_rw;
    make_routing(n_tok, top_k, n_expert, 9101 + type, /*zipf_skew=*/true, h_ids, h_rw);

    const auto h_gate = make_random_experts(type, n_expert, hidden, dim, 9201 + type, false);
    const auto h_up   = make_random_experts(type, n_expert, hidden, dim, 9301 + type, false);
    const auto h_down = make_random_experts(type, n_expert, dim, hidden, 9401 + type, false);
    const std::size_t mat_b = V2::matrix_bytes(type, hidden, dim);

    float *d_x = nullptr, *d_rw = nullptr, *d_out_ref = nullptr, *d_out_v2 = nullptr;
    std::int32_t* d_ids = nullptr;
    std::uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
    CK(cudaMalloc(&d_out_ref, static_cast<std::size_t>(n_tok) * dim * sizeof(float)));
    CK(cudaMalloc(&d_out_v2,  static_cast<std::size_t>(n_tok) * dim * sizeof(float)));
    CK(cudaMalloc(&d_gate, h_gate.size()));
    CK(cudaMalloc(&d_up,   h_up.size()));
    CK(cudaMalloc(&d_down, h_down.size()));

    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_up,   h_up.data(),   h_up.size(),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice));

    const double flops = static_cast<double>(n_tok) * top_k * 3.0 * 2.0 * dim * hidden;
    const double tflops_num = flops * 1e-12;

    // 1. Baseline Hy4.1 pgemm 5-pass MoE
    RefScratch rs;
    rs.alloc(n_expert, top_k, n_tok, dim, hidden);
    run_pgemm_ref(pg_ctx, rs, d_x, d_gate, d_up, d_down, type, type, type, dim, hidden, n_expert, top_k, n_tok,
                  d_ids, d_rw, clamp, d_out_ref, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> h_ref(static_cast<std::size_t>(n_tok) * dim);
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CK(cudaEventRecord(ev0, st));
    for (int it = 0; it < iters; ++it) {
        run_pgemm_ref(pg_ctx, rs, d_x, d_gate, d_up, d_down, type, type, type, dim, hidden, n_expert, top_k, n_tok,
                      d_ids, d_rw, clamp, d_out_ref, st);
    }
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ref_ms_total = 0.0f;
    CK(cudaEventElapsedTime(&ref_ms_total, ev0, ev1));
    const double ref_ms = static_cast<double>(ref_ms_total) / iters;
    const double ref_tf = tflops_num / (ref_ms * 1e-3);
    const double ref_sc_mib = static_cast<double>(rs.total_bytes) / (1024.0 * 1024.0);
    rs.free_all();

    // 2. Fused MoE v2 (INT8 TC & Blackwell MXFP8)
    const std::size_t v2_sc_b = V2::scratch_bytes(dim, hidden, n_expert, top_k, n_tok, /*dm16=*/true);
    const std::size_t v2_sc32 = V2::scratch_bytes(dim, hidden, n_expert, top_k, n_tok, /*dm16=*/false);
    void* d_sc = nullptr;
    CK(cudaMalloc(&d_sc, v2_sc32));

    auto bench_v2 = [&](V2::Backend bk, bool dm16, const char* name) {
        if (bk == V2::Backend::Mxfp8Sm120 && !V2::mxfp8_available()) return;
        V2::LaunchParams p{};
        p.routed_in = d_x;
        p.weights.gate_base = d_gate; p.weights.up_base = d_up; p.weights.down_base = d_down;
        p.weights.gate_stride = mat_b; p.weights.up_stride = mat_b; p.weights.down_stride = mat_b;
        p.gate_type = type; p.up_type = type; p.down_type = type;
        p.dim = dim; p.hidden = hidden; p.n_expert = n_expert; p.top_k = top_k; p.n_tok = n_tok;
        p.ids = d_ids; p.rw = d_rw; p.swiglu_clamp = clamp; p.latent_out = d_out_v2;
        p.dm16 = dm16; p.backend = bk; p.scratch = d_sc; p.scratch_bytes = dm16 ? v2_sc_b : v2_sc32;

        // Warmup + accuracy verify
        if (!V2::run_fused_moe(p, st)) {
            std::printf("  %-8s %-15s LAUNCH FAILED\n", fmt_name(type), name);
            ++g_fail;
            return;
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_got(h_ref.size());
        CK(cudaMemcpy(h_got.data(), d_out_v2, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Metrics m = compare_vectors(h_ref, h_got);

        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < iters; ++it) {
            V2::run_fused_moe(p, st);
        }
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms_tot = 0.0f;
        CK(cudaEventElapsedTime(&ms_tot, ev0, ev1));
        const double ms = static_cast<double>(ms_tot) / iters;
        const double tf = tflops_num / (ms * 1e-3);
        const double sc_mib = static_cast<double>(dm16 ? v2_sc_b : v2_sc32) / (1024.0 * 1024.0);
        std::printf("  %-8s | %-15s | %7.3f ms | %7.2f TF | %5.2fx | %6.1f MiB | cos=%.6f max=%.2e\n",
                    fmt_name(type), name, ms, tf, ref_ms / ms, sc_mib, m.cos_sim, m.max_abs);
    };

    std::printf("  %-8s | %-15s | %7.3f ms | %7.2f TF |  1.00x | %6.1f MiB | reference\n",
                fmt_name(type), "pgemm_ref", ref_ms, ref_tf, ref_sc_mib);
    bench_v2(V2::Backend::Int8Tc,     true,  "v2_int8_dm16");
    bench_v2(V2::Backend::Int8Tc,     false, "v2_int8_fp32");
    bench_v2(V2::Backend::Mxfp8Sm120, true,  "v3_mxfp8_dm16");
    bench_v2(V2::Backend::Mxfp8Sm120, false, "v3_mxfp8_fp32");
    std::printf("  -----------------------------------------------------------------------------------------------\n");

    cudaFree(d_sc);
    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_ids);
    cudaFree(d_out_ref); cudaFree(d_out_v2);
    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_down);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    int iters = 10;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=================================================================================================\n");
    std::printf("Hy4.1-Flash Fused MoE Prefill v2 + Blackwell MXFP8 Verification & Benchmark\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Backends: int8_available=%d  mxfp8_available=%d  mxfp8_recommended=%d  auto=%s\n",
                V2::int8_available(dev) ? 1 : 0, V2::mxfp8_available(dev) ? 1 : 0,
                V2::mxfp8_recommended(dev) ? 1 : 0, V2::active_backend_name(V2::Backend::Auto, dev));
    std::printf("=================================================================================================\n\n");

    V2::reset_stats();

    std::printf("[1] Exact Numerical Accuracy & Mode Coverage (T=384, top_k=16, n_expert=64, dim=1536, hidden=1536)\n");
    // All 4 official GSQ-RCO quants
    check_case("IQ2_XXS (flat stride)",         V2::kTypeIQ2_XXS, V2::kTypeIQ2_XXS, V2::kTypeIQ2_XXS, 384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("IQ2_S   (flat stride)",         V2::kTypeIQ2_S,   V2::kTypeIQ2_S,   V2::kTypeIQ2_S,   384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Q2_K    (folded int8)",         V2::kTypeQ2_K,    V2::kTypeQ2_K,    V2::kTypeQ2_K,    384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Q3_K    (folded int8)",         V2::kTypeQ3_K,    V2::kTypeQ3_K,    V2::kTypeQ3_K,    384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Q3_K    (extreme -128/+124)",   V2::kTypeQ3_K,    V2::kTypeQ3_K,    V2::kTypeQ3_K,    256, 16, 32, 1536, 1536, 7.0f, 0, true,  false);
    // Extended 4 formats
    check_case("IQ3_XXS (flat stride)",         V2::kTypeIQ3_XXS, V2::kTypeIQ3_XXS, V2::kTypeIQ3_XXS, 384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("IQ3_S   (flat stride)",         V2::kTypeIQ3_S,   V2::kTypeIQ3_S,   V2::kTypeIQ3_S,   384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Q4_K    (flat stride)",         V2::kTypeQ4_K,    V2::kTypeQ4_K,    V2::kTypeQ4_K,    384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Q6_K    (flat stride)",         V2::kTypeQ6_K,    V2::kTypeQ6_K,    V2::kTypeQ6_K,    384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    // Mixed Gate != Up GSQ-RCO pairs
    check_case("Mixed IQ2_XXS + Q3_K -> IQ2_S", V2::kTypeIQ2_XXS, V2::kTypeQ3_K,    V2::kTypeIQ2_S,   384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    check_case("Mixed Q2_K + IQ2_S -> Q3_K",    V2::kTypeQ2_K,    V2::kTypeIQ2_S,   V2::kTypeQ3_K,    384, 16, 64, 1536, 1536, 7.0f, 0, false, false);
    // Per-expert pointer tables (Mode 1), contiguous blob pointers (Mode 2), and partial-VRAM slot_of + accumulate
    check_case("IQ2_XXS (gate/up/down ptrs)",   V2::kTypeIQ2_XXS, V2::kTypeIQ2_XXS, V2::kTypeIQ2_XXS, 384, 16, 64, 1536, 1536, 7.0f, 1, false, false);
    check_case("Q3_K    (b.blob[] ptrs)",       V2::kTypeQ3_K,    V2::kTypeQ3_K,    V2::kTypeQ3_K,    384, 16, 64, 1536, 1536, 7.0f, 2, false, false);
    check_case("IQ2_S   (partial slot_of 2x)",  V2::kTypeIQ2_S,   V2::kTypeIQ2_S,   V2::kTypeIQ2_S,   384, 16, 64, 1536, 1536, 7.0f, 0, false, true);

    // Exact power-of-2 MXFP8 identity proof (verifies 0 indexing/swizzle/UE8M0 errors across both TR=64 and TR=128!)
    if (V2::mxfp8_available(dev)) {
        std::printf("\n[1b] Blackwell MXFP8 Exact Power-of-2 Identity Verification (TR=64 & TR=128)\n");
        for (int nt : {64, 128}) {
            const int dim = 256, hidden = 256, type = V2::kTypeIQ2_XXS;
            const std::size_t mb = V2::matrix_bytes(type, hidden, dim);
            const std::size_t bb = V2::block_bytes(type);
            std::vector<float> hx(static_cast<std::size_t>(nt) * dim);
            for (int t = 0; t < nt; ++t)
                for (int k = 0; k < dim; ++k) hx[static_cast<std::size_t>(t) * dim + k] = ((t + k) & 1) ? 1.0f : -0.5f;
            std::vector<std::int32_t> hids(static_cast<std::size_t>(nt), 0);
            std::vector<float> hrw(static_cast<std::size_t>(nt), 1.0f);
            std::vector<std::uint8_t> hg(mb, 0), hu(mb, 0), hd(mb, 0);
            for (std::size_t i = 0; i < mb; i += bb) {
                hg[i] = hu[i] = hd[i] = 0x00;
                hg[i + 1] = hu[i + 1] = hd[i + 1] = 0x14;  // d = 2^-10 exact
                if (((i / bb) & 1u) == 1u) { hu[i + 6] = 0x03; hd[i + 6] = 0x05; }
            }
            float *dx = nullptr, *drw = nullptr, *do1 = nullptr, *do2 = nullptr;
            std::int32_t* dids = nullptr;
            std::uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
            void* dsc = nullptr;
            const std::size_t sb = V2::scratch_bytes(dim, hidden, 1, 1, nt, false);
            CK(cudaMalloc(&dx, hx.size() * 4u)); CK(cudaMemcpy(dx, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&drw, hrw.size() * 4u)); CK(cudaMemcpy(drw, hrw.data(), hrw.size() * 4u, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dids, hids.size() * 4u)); CK(cudaMemcpy(dids, hids.data(), hids.size() * 4u, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dg, mb)); CK(cudaMemcpy(dg, hg.data(), mb, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&du, mb)); CK(cudaMemcpy(du, hu.data(), mb, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dd, mb)); CK(cudaMemcpy(dd, hd.data(), mb, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&do1, hx.size() * 4u)); CK(cudaMalloc(&do2, hx.size() * 4u));
            CK(cudaMalloc(&dsc, sb));

            V2::LaunchParams p{};
            p.routed_in = dx; p.weights.gate_base = dg; p.weights.up_base = du; p.weights.down_base = dd;
            p.weights.gate_stride = mb; p.weights.up_stride = mb; p.weights.down_stride = mb;
            p.gate_type = type; p.up_type = type; p.down_type = type; p.dim = dim; p.hidden = hidden;
            p.n_expert = 1; p.top_k = 1; p.n_tok = nt; p.ids = dids; p.rw = drw; p.swiglu_clamp = 7.0f;
            p.dm16 = false; p.scratch = dsc; p.scratch_bytes = sb;
            p.latent_out = do1; p.backend = V2::Backend::Int8Tc;     V2::run_fused_moe(p, nullptr);
            p.latent_out = do2; p.backend = V2::Backend::Mxfp8Sm120; V2::run_fused_moe(p, nullptr);
            CK(cudaDeviceSynchronize());

            std::vector<float> o1(hx.size()), o2(hx.size());
            CK(cudaMemcpy(o1.data(), do1, o1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o2.data(), do2, o2.size() * 4u, cudaMemcpyDeviceToHost));
            const Metrics m = compare_vectors(o1, o2);
            const bool ok = (m.cos_sim >= 0.999999) && (m.max_abs < 1e-4);
            std::printf("  [%s] Exact-Pow2 IQ2_XXS (TR=%3d)        MXFP8 vs INT8    cos=%.7f  rel_rmse=%.3e  max_abs=%.3e\n",
                        ok ? "PASS" : "FAIL", nt, m.cos_sim, m.rel_rmse, m.max_abs);
            if (!ok) ++g_fail;
            cudaFree(dx); cudaFree(drw); cudaFree(dids); cudaFree(dg); cudaFree(du); cudaFree(dd);
            cudaFree(do1); cudaFree(do2); cudaFree(dsc);
        }
    }

    if (do_bench) {
        std::printf("\n[2] Full Hy4.1-Flash MoE Prefill Benchmark (T=4096, top_k=16, n_expert=512, dim=1536, hidden=1536, clamp=7.0, iters=%d)\n",
                    iters);
        std::printf("  Quant    | Path            |   Time     |  TFLOPS    | Speedup| Scratch    | Accuracy vs pgemm_ref\n");
        std::printf("  -----------------------------------------------------------------------------------------------\n");
        run_benchmark_4096(V2::kTypeIQ2_XXS, 4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeIQ2_S,   4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeQ2_K,    4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeQ3_K,    4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeIQ3_XXS, 4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeIQ3_S,   4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeQ4_K,    4096, 16, 512, 1536, 1536, 7.0f, iters);
        run_benchmark_4096(V2::kTypeQ6_K,    4096, 16, 512, 1536, 1536, 7.0f, iters);
    }

    const V2::Stats s = V2::stats();
    std::printf("\n[3] Dispatch Proof Telemetry:\n");
    std::printf("  group_launches=%llu  int8_gu=%llu  int8_down=%llu  q3k_folded=%llu  q2k_folded=%llu\n",
                (unsigned long long) s.group_launches, (unsigned long long) s.int8_gu_launches,
                (unsigned long long) s.int8_down_launches, (unsigned long long) s.q3k_folded_launches,
                (unsigned long long) s.q2k_folded_launches);
    std::printf("  mxfp8_gu=%llu  mxfp8_down=%llu  combine_dm16=%llu  combine_dm32=%llu\n",
                (unsigned long long) s.mxfp8_gu_launches, (unsigned long long) s.mxfp8_down_launches,
                (unsigned long long) s.combine_dm16_launches, (unsigned long long) s.combine_dm32_launches);

    std::printf("\nResult: %s (%d failures)\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
