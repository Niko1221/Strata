// src/q4lite/sycl/q4_sy_gdn.cpp - Self-contained SYCL GatedDeltaNet kernels for Qwen4-35B-A3B (decode, verify/commit, and
// 64-token chunk-parallel FP32 scan), with HF grouped head pairing (STRATA_GDN_QH) and Xe2 256-GRF support.
#ifndef STRATA_GDN_PAIR_GROUPED
#define STRATA_GDN_PAIR_GROUPED 1
#endif

#include "../q4_gdn.hpp"
#include "../q4_stageprof.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "sycl/ling32_sy.hpp"

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define Q4_GDN_GRF 1
#else
#define Q4_GDN_GRF 0
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::ling32::gpu {
int moe_is_xe2(cudaStream_t s);
}

namespace strata::q4lite {

namespace sy = strata::ling32::gpu::sy;

namespace {

constexpr int S = 128;
constexpr int kWarp = 32;
constexpr float kEps = 1e-6f;
constexpr int RG = 4;            // row groups in fused step_norm (4 x 128 = 512 threads)
constexpr int RPG = S / RG;      // 32 rows per thread
constexpr int CH = 64;           // chunk size of chunk-parallel prefill scan
constexpr int NS = 32;           // value columns per fwd CTA
constexpr int NSE = S / NS;      // 4 column slices per head
constexpr int SEG = 32;          // chunks per segment

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

bool fail(std::string& err, const char* what) {
    err = what;
    return false;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
bool shape_ok(const GdnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.S != g.ssm_state_size || s.hk != g.ssm_k_heads || s.hv != g.ssm_v_heads || s.conv_k != 4 || s.S != S) {
        err = "gdn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}

template <class F>
inline void launch_grf(cudaStream_t s, int grid, int block, size_t smem, bool grf256, F f) {
    auto& q = strata::sy::queue_of(s);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
#if Q4_GDN_GRF
        if (grf256) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                               f(sy::Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
                           });
            return;
        }
#else
        (void)grf256;
#endif
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           f(sy::Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
                       });
    });
}

void gates_launch(const GdnShape& s, const GdnWeights& w, const float* a, const float* b, float* gate, float* beta, int N, cudaStream_t st) {
    const int total = N * s.hv;
    const int hv = s.hv;
    const float *dt = w.dt_bias, *ssm_a = w.ssm_a;
    sy::launch(st, (total + 127) / 128, 128, 0, [=](sy::Blk bk, char*) {
        const int i = bk.bid() * bk.bdim() + bk.tid();
        if (i >= total) return;
        const int h = i % hv;
        const float v = a[i] + dt[h];
        const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
        gate[i] = sp * ssm_a[h];
        beta[i] = 1.0f / (1.0f + sycl::exp(-b[i]));
    });
}

void set_keep_launch(GdnScratch& sc, int n, cudaStream_t st) {
    int32_t* keep = sc.keep;
    strata::sy::queue_of(st).single_task([=] { keep[0] = n; });
}

// Single-token decode: causal conv4 + SiLU + L2 norm (history updated in place)
void sy_fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, cudaStream_t st) {
    const int nblocks = channels / S;
    sy::launch(st, nblocks, S, (S / kWarp) * sizeof(float), [=](sy::Blk bk, char* smem) {
        float* part = reinterpret_cast<float*>(smem);
        const int blk = bk.bid(), tid = bk.tid();
        const int c = blk * S + tid;
        const float h0 = history[static_cast<size_t>(c) * 3 + 0];
        const float h1 = history[static_cast<size_t>(c) * 3 + 1];
        const float h2 = history[static_cast<size_t>(c) * 3 + 2];
        const float x3 = qkv[c];
        history[static_cast<size_t>(c) * 3 + 0] = h1;
        history[static_cast<size_t>(c) * 3 + 1] = h2;
        history[static_cast<size_t>(c) * 3 + 2] = x3;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float sum = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + x3 * cw[3];
        float y = sum / (1.0f + sycl::exp(-sum));
        if (blk < qk_heads) {
            float sq = y * y;
            for (int o = kWarp / 2; o > 0; o >>= 1) sq += bk.shfl_xor(sq, o);
            if ((tid & (kWarp - 1)) == 0) part[tid / kWarp] = sq;
            bk.sync();
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < S / kWarp; ++i) ss += part[i];
            y *= sycl::rsqrt(ss + eps);
        }
        h[c] = y;
    });
}

// Multi-token verify: causal conv4 + SiLU + L2 norm WITHOUT writing history
void sy_gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, int N, cudaStream_t st) {
    const int gy = channels / S;
    sy::launch(st, N * gy, S, (S / kWarp) * sizeof(float), [=](sy::Blk bk, char* smem) {
        float* part = reinterpret_cast<float*>(smem);
        const int t = bk.bid() / gy, by = bk.bid() % gy, tid = bk.tid();
        const int c = by * S + tid;
        float x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = t - 3 + k;
            x[k] = j >= 0 ? qkv[static_cast<size_t>(j) * channels + c] : history[static_cast<size_t>(c) * 3 + (j + 3)];
        }
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float sum = x[0] * cw[0] + x[1] * cw[1] + x[2] * cw[2] + x[3] * cw[3];
        float y = sum / (1.0f + sycl::exp(-sum));
        if (by < qk_heads) {
            float sq = y * y;
            for (int o = kWarp / 2; o > 0; o >>= 1) sq += bk.shfl_xor(sq, o);
            if ((tid & (kWarp - 1)) == 0) part[tid / kWarp] = sq;
            bk.sync();
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < S / kWarp; ++i) ss += part[i];
            y *= sycl::rsqrt(ss + eps);
        }
        h[static_cast<size_t>(t) * channels + c] = y;
    });
}

// Commit n_keep tokens of qkv into conv history
void sy_gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, cudaStream_t st) {
    sy::launch(st, (channels + 127) / 128, 128, 0, [=](sy::Blk bk, char*) {
        const int c = bk.bid() * bk.bdim() + bk.tid();
        if (c >= channels) return;
        const int N = *n_keep;
        if (N <= 0) return;
        float nh[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = N + j;
            nh[j] = i < 3 ? history[static_cast<size_t>(c) * 3 + i] : qkv[static_cast<size_t>(i - 3) * channels + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) history[static_cast<size_t>(c) * 3 + j] = nh[j];
    });
}

// Single-token GDN step + gated RMSNorm (512 threads = 4 row groups x 128 cols; 256-GRF on Xe2)
void sy_fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, int h_k, int h_v, cudaStream_t st) {
    const size_t smem = (2 * S + 2 * RG * S + (S * RG / 32)) * sizeof(float);
    const bool grf = strata::ling32::gpu::moe_is_xe2(st) != 0;
    launch_grf(st, h_v, S * RG, smem, grf, [=](sy::Blk bk, char* smemp) {
        float* sk = reinterpret_cast<float*>(smemp);
        float* sq = sk + S;
        float* red_kv = sq + S;               // [RG][S]
        float* red_o = red_kv + RG * S;       // [RG][S]
        float* wsum = red_o + RG * S;         // [S * RG / 32]
        const int head = bk.bid();
        const int tid = bk.tid();
        const int col = tid & (S - 1);        // 0..127
        const int rg = tid >> 7;              // 0..3
        const int qh = STRATA_GDN_QH(head, h_k, h_v);
        if (tid < S) {
            sk[tid] = k[qh * S + tid];
            sq[tid] = q[qh * S + tid];
        }
        float s[RPG];
        float* base = state + (static_cast<size_t>(rg * RPG) * h_v + head) * S + col;
        const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
        bk.sync();
        const float g = sycl::exp(gate[head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
        red_kv[rg * S + col] = kv;
        bk.sync();
        const float kv_col = red_kv[0 * S + col] + red_kv[1 * S + col] + red_kv[2 * S + col] + red_kv[3 * S + col];
        const float delta = (v[head * S + col] - g * kv_col) * beta[head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * RPG + r], o);
            base[r * row_stride] = s[r];
        }
        red_o[rg * S + col] = o;
        bk.sync();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0 * S + col] + red_o[1 * S + col] + red_o[2 * S + col] + red_o[3 * S + col]) * sycl::rsqrt(static_cast<float>(S));
            sq_part = oc * oc;
            for (int off = 16; off >= 1; off >>= 1) sq_part += bk.shfl_xor(sq_part, off);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
        }
        bk.sync();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float zz = z[head * S + col];
            y[head * S + col] = oc * sycl::rsqrt(ss / static_cast<float>(S) + eps) * gamma[col] * (1.0f / (1.0f + sycl::exp(-zz)));
        }
    });
}

// Multi-token window GDN step:
//   n_keep == nullptr -> verify mode (writes all T outputs, state NOT written)
//   n_keep != nullptr -> commit mode (advances state by *n_keep tokens and writes state)
void sy_gdn_step_norm_multi(float* state, const float* hbuf, int C, const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, int h_k, int h_v, int T, const int32_t* n_keep, cudaStream_t st) {
    const size_t smem = (2 * S + 2 * RG * S + (S * RG / 32)) * sizeof(float);
    const bool grf = strata::ling32::gpu::moe_is_xe2(st) != 0;
    launch_grf(st, h_v, S * RG, smem, grf, [=](sy::Blk bk, char* smemp) {
        const int n = n_keep ? *n_keep : T;
        if (n <= 0) return;
        float* sk = reinterpret_cast<float*>(smemp);
        float* sq = sk + S;
        float* red_kv = sq + S;
        float* red_o = red_kv + RG * S;
        float* wsum = red_o + RG * S;
        const int head = bk.bid();
        const int tid = bk.tid();
        const int col = tid & (S - 1);
        const int rg = tid >> 7;
        const int qh = STRATA_GDN_QH(head, h_k, h_v);
        const int qk = S * h_k;
        const int value_dim = S * h_v;
        float s[RPG];
        float* base = state + (static_cast<size_t>(rg * RPG) * h_v + head) * S + col;
        const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

        for (int t = 0; t < n; ++t) {
            const float* ht = hbuf + static_cast<size_t>(t) * C;
            if (tid < S) {
                sq[tid] = ht[qh * S + tid];
                sk[tid] = ht[qk + qh * S + tid];
            }
            bk.sync();
            const float g = sycl::exp(gate[static_cast<size_t>(t) * h_v + head]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
            red_kv[rg * S + col] = kv;
            bk.sync();
            const float kv_col = red_kv[0 * S + col] + red_kv[1 * S + col] + red_kv[2 * S + col] + red_kv[3 * S + col];
            const float vt = ht[2 * qk + head * S + col];
            const float delta = (vt - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
                if (!n_keep) o = sycl::fma(s[r], sq[rg * RPG + r], o);
            }
            if (!n_keep) {
                red_o[rg * S + col] = o;
                bk.sync();
                float oc = 0.0f, sq_part = 0.0f;
                if (rg == 0) {
                    oc = (red_o[0 * S + col] + red_o[1 * S + col] + red_o[2 * S + col] + red_o[3 * S + col]) * sycl::rsqrt(static_cast<float>(S));
                    sq_part = oc * oc;
                    for (int off = 16; off >= 1; off >>= 1) sq_part += bk.shfl_xor(sq_part, off);
                    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
                }
                bk.sync();
                if (rg == 0) {
                    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                    const float zz = z[static_cast<size_t>(t) * value_dim + head * S + col];
                    y[static_cast<size_t>(t) * value_dim + head * S + col] =
                        oc * sycl::rsqrt(ss / static_cast<float>(S) + eps) * gamma[col] * (1.0f / (1.0f + sycl::exp(-zz)));
                }
            }
            bk.sync();
        }
        if (n_keep) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    });
}

// ================================================================================================ 64-token chunk-parallel FP32 scan
struct ChunkWs {
    float* A = nullptr;
    float* P = nullptr;
    float* gcum = nullptr;
    size_t cap = 0;
    void ensure(size_t chunks, int hv) {
        if (chunks <= cap) return;
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
        cudaGetLastError();
        cap = chunks;
        const size_t mat = chunks * hv * CH * CH;
        if (cudaMalloc(&A, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&P, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&gcum, chunks * CH * hv * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "q4lite gdn_chunk: workspace alloc failed\n");
            std::abort();
        }
    }
    ~ChunkWs() {
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
    }
};

ChunkWs& chunk_ws() {
    static thread_local ChunkWs w[8];
    int dev = 0;
    cudaGetDevice(&dev);
    return w[(dev >= 0 && dev < 8) ? dev : 0];
}

void sy_gdn_chunk_recurrence(const GdnShape& gs, float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T, cudaStream_t st) {
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    const int HK = gs.hk, HV = gs.hv, C = gs.conv_dim();
    ChunkWs& w = chunk_ws();
    const size_t chunks_total = static_cast<size_t>(T64 / CH);
    w.ensure(chunks_total < SEG ? (chunks_total ? chunks_total : 1) : SEG, HV);
    const bool grf = strata::ling32::gpu::moe_is_xe2(st) != 0;
    const size_t max_slm = strata::sy::queue_of(st).get_device().get_info<sycl::info::device::local_mem_size>();

    for (int64_t t0 = 0; t0 < T64; t0 += static_cast<int64_t>(SEG) * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = static_cast<int>(left < SEG ? left : SEG);
        const int ntok = nch * CH;
        float* gcum = w.gcum;
        float* A = w.A;
        float* P = w.P;
        const float* gate0 = gate + t0 * HV;
        const float* h0 = h + t0 * C;
        const float* beta0 = beta + t0 * HV;
        float* oc0 = oc + t0 * HV * S;

        // 1. Inclusive cumsum of gate per (chunk, head)
        sy::launch(st, nch * HV, CH, CH * sizeof(float), [=](sy::Blk bk, char* smem) {
            float* sh = reinterpret_cast<float*>(smem);
            const int ch = bk.bid() % nch, hh = bk.bid() / nch, tx = bk.tid();
            const int lt = ch * CH + tx;
            sh[tx] = lt < ntok ? gate0[static_cast<size_t>(lt) * HV + hh] : 0.0f;
            bk.sync();
#pragma unroll
            for (int off = 1; off < CH; off <<= 1) {
                const float add = tx >= off ? sh[tx - off] : 0.0f;
                bk.sync();
                sh[tx] += add;
                bk.sync();
            }
            if (lt < ntok) gcum[static_cast<size_t>(lt) * HV + hh] = sh[tx];
        });
        sp_mark(static_cast<int>(T), st, "gdn_cr_cumsum");

        // 2. Decayed Gram matrices A and P per (chunk, head)
        constexpr int SP = S + 1;
        const size_t kkt_smem = 2 * CH * SP * sizeof(float);
        if (max_slm >= kkt_smem) {
            sy::launch(st, nch * HV, 128, kkt_smem, [=](sy::Blk bk, char* smem) {
                float* ks = reinterpret_cast<float*>(smem);
                float* qs = ks + CH * SP;
                const int ch = bk.bid() % nch, hh = bk.bid() / nch;
                const int qh = STRATA_GDN_QH(hh, HK, HV);
                const size_t base = static_cast<size_t>(ch) * CH;
                const float* kh = h0 + base * C + static_cast<size_t>(HK) * S + static_cast<size_t>(qh) * S;
                const float* qh_ = h0 + base * C + static_cast<size_t>(qh) * S;
                for (int i = bk.tid(); i < CH * S; i += bk.bdim()) {
                    const int t = i / S, j = i % S;
                    ks[t * SP + j] = kh[static_cast<size_t>(t) * C + j];
                    qs[t * SP + j] = qh_[static_cast<size_t>(t) * C + j];
                }
                bk.sync();
                float* Ap = A + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                float* Pp = P + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                for (int p = bk.tid(); p < CH * CH; p += bk.bdim()) {
                    const int t = p / CH, s = p % CH;
                    if (s > t) continue;
                    const float dec = sycl::exp(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 4
                    for (int i = 0; i < S; i += 2) {
                        pq = sycl::fma(qs[t * SP + i], ks[s * SP + i], pq);
                        pq1 = sycl::fma(qs[t * SP + i + 1], ks[s * SP + i + 1], pq1);
                    }
                    Pp[t * CH + s] = (pq + pq1) * dec;
                    if (s < t) {
                        float pk = 0.0f, pk1 = 0.0f;
#pragma unroll 4
                        for (int i = 0; i < S; i += 2) {
                            pk = sycl::fma(ks[t * SP + i], ks[s * SP + i], pk);
                            pk1 = sycl::fma(ks[t * SP + i + 1], ks[s * SP + i + 1], pk1);
                        }
                        Ap[t * CH + s] = (pk + pk1) * dec * beta0[(base + t) * HV + hh];
                    }
                }
            });
        } else {
            sy::launch(st, nch * HV, 128, 0, [=](sy::Blk bk, char*) {
                const int ch = bk.bid() % nch, hh = bk.bid() / nch;
                const int qh = STRATA_GDN_QH(hh, HK, HV);
                const size_t base = static_cast<size_t>(ch) * CH;
                const float* kh = h0 + base * C + static_cast<size_t>(HK) * S + static_cast<size_t>(qh) * S;
                const float* qh_ = h0 + base * C + static_cast<size_t>(qh) * S;
                float* Ap = A + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                float* Pp = P + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                for (int p = bk.tid(); p < CH * CH; p += bk.bdim()) {
                    const int t = p / CH, s = p % CH;
                    if (s > t) continue;
                    const float dec = sycl::exp(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    float pq = 0.0f, pq1 = 0.0f;
                    for (int i = 0; i < S; i += 2) {
                        pq = sycl::fma(qh_[static_cast<size_t>(t) * C + i], kh[static_cast<size_t>(s) * C + i], pq);
                        pq1 = sycl::fma(qh_[static_cast<size_t>(t) * C + i + 1], kh[static_cast<size_t>(s) * C + i + 1], pq1);
                    }
                    Pp[t * CH + s] = (pq + pq1) * dec;
                    if (s < t) {
                        float pk = 0.0f, pk1 = 0.0f;
                        for (int i = 0; i < S; i += 2) {
                            pk = sycl::fma(kh[static_cast<size_t>(t) * C + i], kh[static_cast<size_t>(s) * C + i], pk);
                            pk1 = sycl::fma(kh[static_cast<size_t>(t) * C + i + 1], kh[static_cast<size_t>(s) * C + i + 1], pk1);
                        }
                        Ap[t * CH + s] = (pk + pk1) * dec * beta0[(base + t) * HV + hh];
                    }
                }
            });
        }

        sp_mark(static_cast<int>(T), st, "gdn_cr_gram");
        // 3. Chunk-serial forward scan (43.5 KiB SLM, state slice in registers with 256-GRF)
        const size_t fwd_smem = (2 * 2 * 4 * NS + CH * NS + 2 * CH * CH + CH * 2) * sizeof(float);
        launch_grf(st, NSE * HV, 128, fwd_smem, grf, [=](sy::Blk bk, char* smem) {
            float* red = reinterpret_cast<float*>(smem);            // [2][2][4][NS] = 512 floats
            float* dlt = red + 2 * 2 * 4 * NS;                      // [CH][NS] = 2048 floats
            float* As = dlt + CH * NS;                              // [CH][CH] = 4096 floats
            float* Ps = As + CH * CH;                               // [CH][CH] = 4096 floats
            float* ex = Ps + CH * CH;                               // [CH][2] = 128 floats

            const int sl = bk.bid() % NSE, hh = bk.bid() / NSE;
            const int j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
            const int tx = bk.tid(), w = tx >> 5, c = tx & 31, col = j0 + c;
            float W[NS];
#pragma unroll
            for (int r = 0; r < NS; ++r) W[r] = state[(static_cast<size_t>(w * NS + r) * HV + hh) * S + col];
            const float rsqrt_S = sycl::rsqrt(static_cast<float>(S));
            for (int ch = 0; ch < nch; ++ch) {
                const size_t base = static_cast<size_t>(ch) * CH;
                const float sg = gcum[(base + CH - 1) * HV + hh];
                const float* Ap = A + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                const float* Pp = P + (static_cast<size_t>(ch) * HV + hh) * CH * CH;
                for (int i = tx; i < CH * CH; i += bk.bdim()) {
                    As[i] = Ap[i];
                    Ps[i] = Pp[i];
                }
                if (tx < CH) {
                    const float gc = gcum[(base + tx) * HV + hh];
                    ex[tx * 2 + 0] = sycl::exp(gc);
                    ex[tx * 2 + 1] = sycl::exp(sg - gc);
                }
                bk.sync();
                const float sg_exp = ex[(CH - 1) * 2 + 0];
                for (int t = 0; t < CH; ++t) {
                    const float* kt = h0 + (base + t) * C + static_cast<size_t>(HK) * S + static_cast<size_t>(qh) * S + w * NS;
                    const float* qt = h0 + (base + t) * C + static_cast<size_t>(qh) * S + w * NS;
                    float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
                    for (int r = 0; r < NS; r += 2) {
                        const float w0 = W[r], w1 = W[r + 1];
                        up = sycl::fma(kt[r], w0, up);
                        up1 = sycl::fma(kt[r + 1], w1, up1);
                        qp = sycl::fma(qt[r], w0, qp);
                        qp1 = sycl::fma(qt[r + 1], w1, qp1);
                    }
                    const int par = (t & 1) * (2 * 4 * NS);
                    red[par + 0 * (4 * NS) + w * NS + c] = up + up1;
                    red[par + 1 * (4 * NS) + w * NS + c] = qp + qp1;
                    bk.sync();
                    if (w == 0) {
                        const float* ru = red + par + 0 * (4 * NS);
                        const float* rq = red + par + 1 * (4 * NS);
                        const float u_t = ru[0 * NS + c] + ru[1 * NS + c] + ru[2 * NS + c] + ru[3 * NS + c];
                        const float qW_t = rq[0 * NS + c] + rq[1 * NS + c] + rq[2 * NS + c] + rq[3 * NS + c];
                        const float bt = beta0[(base + t) * HV + hh];
                        const float v_t = h0[(base + t) * C + static_cast<size_t>(2 * HK) * S + static_cast<size_t>(hh) * S + col];
                        float d = bt * (v_t - ex[t * 2 + 0] * u_t), d1 = 0.0f;
                        for (int s = 0; s < t; s += 2) {
                            d = sycl::fma(-As[t * CH + s], dlt[s * NS + c], d);
                            if (s + 1 < t) d1 = sycl::fma(-As[t * CH + s + 1], dlt[(s + 1) * NS + c], d1);
                        }
                        d += d1;
                        dlt[t * NS + c] = d;
                        float o = ex[t * 2 + 0] * qW_t + Ps[t * CH + t] * d, o1 = 0.0f;
                        for (int s = 0; s < t; s += 2) {
                            o = sycl::fma(Ps[t * CH + s], dlt[s * NS + c], o);
                            if (s + 1 < t) o1 = sycl::fma(Ps[t * CH + s + 1], dlt[(s + 1) * NS + c], o1);
                        }
                        oc0[((base + t) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
                    }
                }
                bk.sync();
#pragma unroll
                for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
                for (int s = 0; s < CH; ++s) {
                    const float* kt = h0 + (base + s) * C + static_cast<size_t>(HK) * S + static_cast<size_t>(qh) * S + w * NS;
                    const float ds = dlt[s * NS + c] * ex[s * 2 + 1];
#pragma unroll
                    for (int r = 0; r < NS; ++r) W[r] = sycl::fma(kt[r], ds, W[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < NS; ++r) state[(static_cast<size_t>(w * NS + r) * HV + hh) * S + col] = W[r];
        });
        sp_mark(static_cast<int>(T), st, "gdn_cr_scan");
    }
}

}  // namespace

size_t gdn_state_bytes(const GdnShape& s) { return static_cast<size_t>(s.hv) * s.S * s.S * sizeof(float); }
size_t gdn_hist_bytes(const GdnShape& s) { return static_cast<size_t>(s.conv_dim()) * (s.conv_k - 1) * sizeof(float); }

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    return al16(static_cast<size_t>(max_n) * s.conv_dim() * 4) + 2 * al16(static_cast<size_t>(max_n) * s.hv * 4) +
           al16(static_cast<size_t>(max_n) * s.val_dim() * 4) + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base) return false;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.max_n = max_n;
    o.h = reinterpret_cast<float*>(p);    p += al16(static_cast<size_t>(max_n) * s.conv_dim() * 4);
    o.gate = reinterpret_cast<float*>(p); p += al16(static_cast<size_t>(max_n) * s.hv * 4);
    o.beta = reinterpret_cast<float*>(p); p += al16(static_cast<size_t>(max_n) * s.hv * 4);
    o.oc = reinterpret_cast<float*>(p);   p += al16(static_cast<size_t>(max_n) * s.val_dim() * 4);
    o.keep = reinterpret_cast<int32_t*>(p);
    return true;
}

size_t gdn_verify_bytes(const GdnShape& s) {
    const size_t n = kGdnVerifyMax;
    return 2 * al16(n * s.conv_dim() * 4) + 2 * al16(n * s.hv * 4) + al16(n * s.val_dim() * 4);
}
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& o) {
    if (!base) return false;
    const size_t n = kGdnVerifyMax;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.qkv = reinterpret_cast<float*>(p);  p += al16(n * s.conv_dim() * 4);
    o.h = reinterpret_cast<float*>(p);    p += al16(n * s.conv_dim() * 4);
    o.gate = reinterpret_cast<float*>(p); p += al16(n * s.hv * 4);
    o.beta = reinterpret_cast<float*>(p); p += al16(n * s.hv * 4);
    o.z = reinterpret_cast<float*>(p);
    o.n = 0;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) {
    sy::launch(st, (hv + 127) / 128, 128, 0, [=](sy::Blk bk, char*) {
        const int i = bk.bid() * bk.bdim() + bk.tid();
        if (i < hv) ssm_a[i] = -sycl::exp(A_log[i]);
    });
}

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    cudaMemsetAsync(st.S, 0, gdn_state_bytes(s), stream);
    cudaMemsetAsync(st.hist, 0, gdn_hist_bytes(s), stream);
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    gates_launch(s, w, a, b, sc.gate, sc.beta, N, stream);
    if (N == 1) {
        sy_fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
        sy_fused_gdn_step_norm(st.S, sc.h, sc.h + static_cast<size_t>(s.hk) * S, sc.h + static_cast<size_t>(2 * s.hk) * S,
                               sc.gate, sc.beta, z, w.norm, kEps, y, s.hk, s.hv, stream);
        return launch_ok(err, "gdn_run(decode)");
    }
    // Prefill conv + L2 norm, then conv history update
    const int gy = C / S;
    const float *hist_p = st.hist, *conv_w = w.conv;
    float* h_out = sc.h;
    sy::launch(stream, N * gy, S, (S / kWarp) * sizeof(float), [=](sy::Blk bk, char* smem) {
        float* part = reinterpret_cast<float*>(smem);
        const int t = bk.bid() / gy, by = bk.bid() % gy, tid = bk.tid();
        const int c = by * S + tid;
        float x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = t - 3 + k;
            x[k] = j >= 0 ? qkv[static_cast<size_t>(j) * C + c] : hist_p[static_cast<size_t>(c) * 3 + (j + 3)];
        }
        const float sum = x[0] * conv_w[static_cast<size_t>(c) * 4 + 0] + x[1] * conv_w[static_cast<size_t>(c) * 4 + 1] +
                          x[2] * conv_w[static_cast<size_t>(c) * 4 + 2] + x[3] * conv_w[static_cast<size_t>(c) * 4 + 3];
        float yv = sum / (1.0f + sycl::exp(-sum));
        if (by < qk_heads) {
            float sq = yv * yv;
            for (int o = kWarp / 2; o > 0; o >>= 1) sq += bk.shfl_xor(sq, o);
            if ((tid & (kWarp - 1)) == 0) part[tid / kWarp] = sq;
            bk.sync();
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < S / kWarp; ++i) ss += part[i];
            yv *= sycl::rsqrt(ss + kEps);
        }
        h_out[static_cast<size_t>(t) * C + c] = yv;
    });
    float* hist_w = st.hist;
    sy::launch(stream, (C + 127) / 128, 128, 0, [=](sy::Blk bk, char*) {
        const int c = bk.bid() * bk.bdim() + bk.tid();
        if (c >= C) return;
        float nh[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = N + j;
            nh[j] = i < 3 ? hist_w[static_cast<size_t>(c) * 3 + i] : qkv[static_cast<size_t>(i - 3) * C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) hist_w[static_cast<size_t>(c) * 3 + j] = nh[j];
    });
    if (!launch_ok(err, "gdn_run(conv)")) return false;
    sp_mark(N, stream, "gdn_gates_conv");

    const int T64 = (N / 64) * 64;
    if (T64 > 0) {
        sy_gdn_chunk_recurrence(s, st.S, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
        sp_mark(N, stream, "gdn_chunk_recurrence");
        const float *oc_p = sc.oc, *gamma = w.norm;
        sy::launch(stream, T64 * s.hv, S, (S / kWarp) * sizeof(float), [=](sy::Blk bk, char* smem) {
            float* part = reinterpret_cast<float*>(smem);
            const size_t row = bk.bid();
            const int tid = bk.tid();
            const float o = oc_p[row * S + tid];
            float sq = o * o;
            for (int k = kWarp / 2; k > 0; k >>= 1) sq += bk.shfl_xor(sq, k);
            if ((tid & (kWarp - 1)) == 0) part[tid / kWarp] = sq;
            bk.sync();
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < S / kWarp; ++i) ss += part[i];
            const float zz = z[row * S + tid];
            y[row * S + tid] = o * sycl::rsqrt(ss / static_cast<float>(S) + kEps) * gamma[tid] * (1.0f / (1.0f + sycl::exp(-zz)));
        });
        if (!launch_ok(err, "gdn_run(chunk)")) return false;
        sp_mark(N, stream, "gdn_norm_gate");
    }
    for (int t0 = T64; t0 < N; t0 += kGdnVerifyMax) {
        const int n = std::min(kGdnVerifyMax, N - t0);
        set_keep_launch(sc, n, stream);
        sy_gdn_step_norm_multi(st.S, sc.h + static_cast<size_t>(t0) * C, C, sc.gate + static_cast<size_t>(t0) * s.hv,
                               sc.beta + static_cast<size_t>(t0) * s.hv, z + static_cast<size_t>(t0) * s.val_dim(), w.norm,
                               kEps, y + static_cast<size_t>(t0) * s.val_dim(), s.hk, s.hv, n, nullptr, stream);
        sy_gdn_step_norm_multi(st.S, sc.h + static_cast<size_t>(t0) * C, C, sc.gate + static_cast<size_t>(t0) * s.hv,
                               sc.beta + static_cast<size_t>(t0) * s.hv, z + static_cast<size_t>(t0) * s.val_dim(), w.norm,
                               kEps, y + static_cast<size_t>(t0) * s.val_dim(), s.hk, s.hv, n, sc.keep, stream);
    }
    return launch_ok(err, "gdn_run(tail)");
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax) return fail(err, "gdn_verify: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    gates_launch(s, w, a, b, vb.gate, vb.beta, N, stream);
    cudaMemcpyAsync(vb.qkv, qkv, static_cast<size_t>(N) * C * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(vb.z, z, static_cast<size_t>(N) * s.val_dim() * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    sy_gdn_conv_l2_multi(st.hist, qkv, w.conv, vb.h, C, qk_heads, kEps, N, stream);
    sy_gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, z, w.norm, kEps, y, s.hk, s.hv, N, nullptr, stream);
    vb.n = N;
    (void)sc;
    return launch_ok(err, "gdn_verify");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n) return fail(err, "gdn_commit: n_keep out of range");
    if (n_keep == 0) { vb.n = 0; return true; }
    const int C = s.conv_dim();
    set_keep_launch(sc, n_keep, stream);
    sy_gdn_conv_commit(st.hist, vb.qkv, C, sc.keep, stream);
    sy_gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, vb.n, sc.keep, stream);
    vb.n = 0;
    return launch_ok(err, "gdn_commit");
}

}  // namespace strata::q4lite
