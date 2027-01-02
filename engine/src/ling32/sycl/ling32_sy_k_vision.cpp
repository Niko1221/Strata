// src/ling32/sycl/ling32_sy_k_vision.cpp - the Ling-3.2-Air picture encoder on an Intel GPU (SYCL).  The interface is ling32_vision_gpu.hpp (the CUDA / HIP one is ling32_vision_gpu.cu).
//
// Same structure as the CUDA encoder: float32 tiled SGEMM (BF16 or float weights), LayerNorm, 2-D rope, an online-softmax attention without an S x S matrix, GELU, the position grid.  The SYCL
// rules of ling32_sy.hpp apply (no double in a kernel: the position-grid weights and the rope tables are computed on the host in double, like the CPU encoder, and uploaded; sub-group 32).
//
// Device memory (the planner reserves 1600 MiB for the encoder, see ling32_main.cpp): the weights stay resident (about 830 MiB, freed by the idle thread or unload()); the activations of one
// picture are allocated per call, about 34 KB per patch (4096 embeddings = 16384 patches: ~0.56 GiB, the MLP is done in row chunks).  A picture that does not fit in the free device memory
// is refused before anything is allocated (encode() returns false with a message: the caller falls back to the CPU encoder), and every allocation failure is caught the same way.
#include "../ling32_vision_gpu.hpp"
#include "ling32_sy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::ling32 {

namespace {

using gpu::sy::Blk;
using gpu::sy::launch;

bool cuok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

constexpr int BM = 64, BN = 64, BK = 16;
constexpr int AQ = 8, AK = 64, AHD = 72;
constexpr int kMlpRows = 4096;   // rows of the MLP intermediate that exist at one time
// the device memory the tier planner leaves to the encoder (ling32_main.cpp: reserve_bytes += 1600 MiB when the GPU picture encoder is in use): weights + the activations of one picture must fit in it.
// The driver's free-memory query is not used for this: on some Level Zero setups it does not move when memory is allocated.
constexpr uint64_t kBudgetBytes = 1600ull << 20;
constexpr uint64_t kMinActivationBytes = 64ull << 20;

inline float bf2f(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

// ---------------------------------------------------------------------------------------------------------------- SGEMM
// C[m, n] = (add ? C : 0) + bias[n] + sum_k A[m, k] * W[n, k];  A float [M, lda], W BF16 or float [N, ldw]; K % 4 == 0, lda and ldw multiples of 4.
// 64 x 64 tile, 16 deep, 256 threads, 4 x 4 per thread, plain fp32 FMA.
void gemm(cudaStream_t s, int M, int N, int K, const float* A, int lda, const void* Wp, bool bf16, int ldw, const float* bias, float* C, int ldc, bool add) {
    const int gx = (N + BN - 1) / BN, gy = (M + BM - 1) / BM;
    const size_t smem = sizeof(float) * BK * (BM + 4) * 2;
    launch(s, gx * gy, 256, smem, [=](Blk b, char* sm) {
        float(*As)[BM + 4] = reinterpret_cast<float(*)[BM + 4]>(sm);
        float(*Bs)[BN + 4] = reinterpret_cast<float(*)[BN + 4]>(sm + sizeof(float) * BK * (BM + 4));
        const int tid = b.tid(), tx = tid & 15, ty = tid >> 4;
        const int n0 = (b.bid() % gx) * BN, m0 = (b.bid() / gx) * BM;
        const int lrow = tid >> 2, lk = (tid & 3) * 4;
        float acc[4][4] = {};
        for (int k0 = 0; k0 < K; k0 += BK) {
            float a[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
            if (m0 + lrow < M && k0 + lk < K) {
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(A + static_cast<size_t>(m0 + lrow) * lda + k0 + lk);
                a[0] = v.x(); a[1] = v.y(); a[2] = v.z(); a[3] = v.w();
            }
            if (n0 + lrow < N && k0 + lk < K) {
                if (bf16) {
                    const uint16_t* p = static_cast<const uint16_t*>(Wp) + static_cast<size_t>(n0 + lrow) * ldw + k0 + lk;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(p), u1 = *reinterpret_cast<const uint32_t*>(p + 2);
                    w[0] = sycl::bit_cast<float>(u0 << 16); w[1] = sycl::bit_cast<float>(u0 & 0xffff0000u);
                    w[2] = sycl::bit_cast<float>(u1 << 16); w[3] = sycl::bit_cast<float>(u1 & 0xffff0000u);
                } else {
                    const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(static_cast<const float*>(Wp) + static_cast<size_t>(n0 + lrow) * ldw + k0 + lk);
                    w[0] = v.x(); w[1] = v.y(); w[2] = v.z(); w[3] = v.w();
                }
            }
            for (int i = 0; i < 4; ++i) { As[lk + i][lrow] = a[i]; Bs[lk + i][lrow] = w[i]; }
            b.sync();
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const sycl::float4 av = *reinterpret_cast<const sycl::float4*>(&As[kk][ty * 4]);
                const sycl::float4 bv = *reinterpret_cast<const sycl::float4*>(&Bs[kk][tx * 4]);
                const float ar[4] = {av.x(), av.y(), av.z(), av.w()}, br[4] = {bv.x(), bv.y(), bv.z(), bv.w()};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = sycl::fma(ar[i], br[j], acc[i][j]);
            }
            b.sync();
        }
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + ty * 4 + i;
            if (m >= M) continue;
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + tx * 4 + j;
                if (n >= N) continue;
                const float v = acc[i][j] + (bias ? bias[n] : 0.0f);
                float* c = C + static_cast<size_t>(m) * ldc + n;
                *c = add ? *c + v : v;
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------- small kernels
inline float warp_sum(const Blk& b, float v) {
    for (int o = 16; o > 0; o >>= 1) v += b.shfl_xor(v, o);
    return v;
}
inline float warp_max(const Blk& b, float v) {
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(v, b.shfl_xor(v, o));
    return v;
}

// LayerNorm over D per row; one warp per row, 8 rows per block of 256 threads; two passes, float accumulation in a fixed order
void layernorm(cudaStream_t s, const float* x, const float* w, const float* bb, float* y, int rows, int D, float eps) {
    launch(s, (rows + 7) / 8, 256, 0, [=](Blk b, char*) {
        const int row = b.bid() * 8 + b.warp(), lane = b.lane();
        if (row >= rows) return;
        const float* xr = x + static_cast<size_t>(row) * D;
        float sum = 0;
        for (int i = lane; i < D; i += 32) sum += xr[i];
        const float mu = warp_sum(b, sum) / D;
        float v = 0;
        for (int i = lane; i < D; i += 32) { const float d = xr[i] - mu; v += d * d; }
        const float inv = 1.0f / sycl::sqrt(warp_sum(b, v) / D + eps);
        float* yr = y + static_cast<size_t>(row) * D;
        for (int i = lane; i < D; i += 32) yr[i] = (xr[i] - mu) * inv * w[i] + bb[i];
    });
}

void gelu(cudaStream_t s, float* x, size_t n, bool erf_form) {
    const int blocks = static_cast<int>(std::min<size_t>(4096, (n + 255) / 256));
    launch(s, blocks, 256, 0, [=](Blk b, char*) {
        for (size_t i = static_cast<size_t>(b.bid()) * 256 + b.tid(); i < n; i += static_cast<size_t>(b.nblk()) * 256) {
            const float v = x[i];
            x[i] = erf_form ? 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865476f)) : 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        }
    });
}

// position grid: x[patch] += w00 * pos[i00] + w01 * pos[i01] + w10 * pos[i10] + w11 * pos[i11] (BF16 rows); the table pt holds per patch 4 row indices and 4 weights (computed on the host in double).  One block per patch.
void pos_embed(cudaStream_t s, float* x, const uint16_t* pos, const int* pidx, const float* pw, int S, int D) {
    launch(s, S, 128, 0, [=](Blk b, char*) {
        const int p = b.bid();
        const int i00 = pidx[p * 4], i01 = pidx[p * 4 + 1], i10 = pidx[p * 4 + 2], i11 = pidx[p * 4 + 3];
        const float w00 = pw[p * 4], w01 = pw[p * 4 + 1], w10 = pw[p * 4 + 2], w11 = pw[p * 4 + 3];
        const uint16_t *p00 = pos + static_cast<size_t>(i00) * D, *p01 = pos + static_cast<size_t>(i01) * D, *p10 = pos + static_cast<size_t>(i10) * D, *p11 = pos + static_cast<size_t>(i11) * D;
        for (int i = b.tid(); i < D; i += 128) x[static_cast<size_t>(p) * D + i] += bf2f(p00[i]) * w00 + bf2f(p01[i]) * w01 + bf2f(p10[i]) * w10 + bf2f(p11[i]) * w11;
    });
}

// 2-D rope on q and k inside qkv [S, 3D]: head dims 0..17 use the row angle, 18..35 the column angle (dim j pairs with j + 36).  cs / sn: [position][nf] (host tables).  grid S, block 128
void rope(cudaStream_t s, float* qkv, const int* prow, const int* pcol, const float* cs, const float* sn, int S, int H, int hd, int D) {
    const int half = hd / 2, nf = half / 2;
    launch(s, S, 128, 0, [=](Blk b, char*) {
        const int sp = b.bid();
        for (int idx = b.tid(); idx < 2 * H * half; idx += 128) {
            const int part = idx / (H * half), hh = (idx / half) % H, j = idx % half;
            const int pos = j < nf ? prow[sp] : pcol[sp];
            const int f = j % nf;
            const float co = cs[pos * nf + f], si = sn[pos * nf + f];
            float* v = qkv + static_cast<size_t>(sp) * 3 * D + part * D + hh * hd;
            const float a = v[j], bq = v[j + half];
            v[j] = a * co - bq * si;
            v[j + half] = bq * co + a * si;
        }
    });
}

// full attention inside the picture, online softmax; one warp per query row, 8 queries and 64 keys per tile.  hd must be 72 (3 values per lane: dims lane, lane + 32, lane + 64 < 72).
void attention(cudaStream_t s, const float* qkv, float* out, int S, int H, int D, float scale) {
    const int gx = (S + AQ - 1) / AQ;
    const size_t smem = sizeof(float) * (AQ * AHD + AK * (AHD + 1) + AK * AHD + AQ * AK);
    launch(s, gx * H, 256, smem, [=](Blk b, char* sm) {
        float* qs = reinterpret_cast<float*>(sm);                // [AQ][AHD]
        float* Ks = qs + AQ * AHD;                               // [AK][AHD + 1]
        float* Vs = Ks + AK * (AHD + 1);                         // [AK][AHD]
        float* ps = Vs + AK * AHD;                               // [AQ][AK]
        const int w = b.warp(), lane = b.lane(), hh = b.bid() / gx, q = (b.bid() % gx) * AQ + w;
        const size_t rs = static_cast<size_t>(3) * D;
        if (q < S)
            for (int d = lane; d < AHD; d += 32) qs[w * AHD + d] = qkv[q * rs + hh * AHD + d];
        float o[3] = {0.f, 0.f, 0.f}, m = -INFINITY, l = 0.f;
        for (int j0 = 0; j0 < S; j0 += AK) {
            b.sync();
            for (int i = b.tid(); i < AK * AHD; i += 256) {
                const int j = i / AHD, d = i % AHD;
                const bool ok = j0 + j < S;
                Ks[j * (AHD + 1) + d] = ok ? qkv[(j0 + j) * rs + D + hh * AHD + d] : 0.f;
                Vs[j * AHD + d] = ok ? qkv[(j0 + j) * rs + 2 * D + hh * AHD + d] : 0.f;
            }
            b.sync();
            if (q < S) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
                for (int d = 0; d < AHD; ++d) {
                    const float qd = qs[w * AHD + d];
                    s0 = sycl::fma(qd, Ks[lane * (AHD + 1) + d], s0);
                    s1 = sycl::fma(qd, Ks[(lane + 32) * (AHD + 1) + d], s1);
                }
                s0 = (j0 + lane < S) ? s0 * scale : -INFINITY;
                s1 = (j0 + lane + 32 < S) ? s1 * scale : -INFINITY;
                const float mn = sycl::fmax(m, warp_max(b, sycl::fmax(s0, s1)));
                const float corr = sycl::exp(m - mn);   // exp(-inf) = 0 on the first tile
                const float p0 = sycl::exp(s0 - mn), p1 = sycl::exp(s1 - mn);
                l = l * corr + warp_sum(b, p0 + p1);
                m = mn;
                ps[w * AK + lane] = p0;
                ps[w * AK + lane + 32] = p1;
                b.warp_sync();
                o[0] *= corr; o[1] *= corr; o[2] *= corr;
#pragma unroll 8
                for (int j = 0; j < AK; ++j) {
                    const float p = ps[w * AK + j];
                    o[0] = sycl::fma(p, Vs[j * AHD + lane], o[0]);
                    o[1] = sycl::fma(p, Vs[j * AHD + lane + 32], o[1]);
                    if (lane < AHD - 64) o[2] = sycl::fma(p, Vs[j * AHD + lane + 64], o[2]);
                }
                b.warp_sync();
            }
        }
        if (q < S) {
            const float inv = 1.0f / l;
            float* op = out + static_cast<size_t>(q) * D + hh * AHD;
            op[lane] = o[0] * inv;
            op[lane + 32] = o[1] * inv;
            if (lane < AHD - 64) op[lane + 64] = o[2] * inv;
        }
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- the encoder object
struct VisionGpu::Dev {
    uint8_t* arena = nullptr;
    uint64_t bytes = 0;
    uint16_t *patch_w = nullptr, *pos = nullptr, *lp0_w = nullptr, *lp2_w = nullptr;
    float *patch_b = nullptr, *merger_w = nullptr, *merger_b = nullptr, *lp0_b = nullptr, *lp2_b = nullptr;
    struct Blk {
        float *n1w, *n1b, *n2w, *n2b, *qkv_b, *proj_b, *fc1_b, *fc2_b;
        uint16_t *qkv_w, *proj_w, *fc1_w, *fc2_w;
    };
    std::vector<Blk> blk;
};

uint64_t vision_gpu_total_bytes(int device) {
    size_t f = 0, t = 0;
    if (cudaSetDevice(device) != cudaSuccess) return 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) t = 0;
    return t;
}

VisionGpu::VisionGpu(const std::string& vision_file, int device, double idle_seconds) : file_(vision_file), device_(device), idle_(idle_seconds) {
    last_use_ = std::chrono::steady_clock::now();
    th_ = std::thread([this] { idle_loop(); });
}

VisionGpu::~VisionGpu() {
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    std::lock_guard<std::mutex> g(mu_);
    unload_locked();
}

bool VisionGpu::loaded() const {
    std::lock_guard<std::mutex> g(mu_);
    return d_ != nullptr;
}
uint64_t VisionGpu::device_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return d_ ? d_->bytes : 0;
}
void VisionGpu::set_idle_seconds(double s) {
    {
        std::lock_guard<std::mutex> g(mu_);
        idle_ = s;
    }
    cv_.notify_all();
}
void VisionGpu::unload() {
    std::lock_guard<std::mutex> g(mu_);
    unload_locked();
}

void VisionGpu::unload_locked() {
    if (!d_) return;
    cudaSetDevice(device_);
    cudaDeviceSynchronize();
    cudaFree(d_->arena);
    delete d_;
    d_ = nullptr;
    ++unloads_;
    if (on_unload_) on_unload_();
}

void VisionGpu::idle_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        if (!d_ || idle_ <= 0) {
            cv_.wait(lk);
            continue;
        }
        const auto deadline = last_use_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(idle_));
        if (std::chrono::steady_clock::now() >= deadline) {
            if (!busy_) unload_locked();
            else cv_.wait_for(lk, std::chrono::milliseconds(200));
            continue;
        }
        cv_.wait_until(lk, deadline);
    }
}

bool VisionGpu::load_locked(std::string& err) {
    if (d_) return true;
    VisionWeights W;   // host copy, released at the end of this function
    if (!W.load(file_, err)) return false;
    cfg_ = W.c;
    if (!cuok(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
    auto up = [](uint64_t& total, size_t n) { const uint64_t o = total; total += (n + 255) & ~size_t(255); return o; };
    uint64_t total = 0;
    struct Item { const void* src; size_t bytes; uint64_t off; };
    std::vector<Item> items;
    auto add = [&](const void* p, size_t n) { items.push_back({p, n, up(total, n)}); return items.size() - 1; };
    const size_t i_patch_w = add(W.patch_w.data(), W.patch_w.size() * 2), i_patch_b = add(W.patch_b.data(), W.patch_b.size() * 4), i_pos = add(W.pos.data(), W.pos.size() * 2),
                 i_mw = add(W.merger_w.data(), W.merger_w.size() * 4), i_mb = add(W.merger_b.data(), W.merger_b.size() * 4), i_l0w = add(W.lp0_w.data(), W.lp0_w.size() * 2),
                 i_l0b = add(W.lp0_b.data(), W.lp0_b.size() * 4), i_l2w = add(W.lp2_w.data(), W.lp2_w.size() * 2), i_l2b = add(W.lp2_b.data(), W.lp2_b.size() * 4);
    struct BI { size_t n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b, qkv_w, proj_w, fc1_w, fc2_w; };
    std::vector<BI> bi;
    for (const auto& b : W.blk)
        bi.push_back({add(b.n1w.data(), b.n1w.size() * 4), add(b.n1b.data(), b.n1b.size() * 4), add(b.n2w.data(), b.n2w.size() * 4), add(b.n2b.data(), b.n2b.size() * 4),
                      add(b.qkv_b.data(), b.qkv_b.size() * 4), add(b.proj_b.data(), b.proj_b.size() * 4), add(b.fc1_b.data(), b.fc1_b.size() * 4), add(b.fc2_b.data(), b.fc2_b.size() * 4),
                      add(b.qkv_w.data(), b.qkv_w.size() * 2), add(b.proj_w.data(), b.proj_w.size() * 2), add(b.fc1_w.data(), b.fc1_w.size() * 2), add(b.fc2_w.data(), b.fc2_w.size() * 2)});
    if (total + kMinActivationBytes > kBudgetBytes) {
        err = "vision gpu: the weights (" + std::to_string(total >> 20) + " MiB) do not fit in the encoder's device memory budget of " + std::to_string(kBudgetBytes >> 20) + " MiB";
        return false;
    }
    uint8_t* arena = nullptr;
    if (!cuok(cudaMalloc(reinterpret_cast<void**>(&arena), total), "cudaMalloc (vision weights)", err)) return false;
    for (const Item& it : items)
        if (!cuok(cudaMemcpy(arena + it.off, it.src, it.bytes, cudaMemcpyHostToDevice), "cudaMemcpy (vision weights)", err)) { cudaFree(arena); return false; }
    Dev* d = new Dev;
    d->arena = arena;
    d->bytes = total;
    auto P = [&](size_t i) { return arena + items[i].off; };
    d->patch_w = reinterpret_cast<uint16_t*>(P(i_patch_w));
    d->patch_b = reinterpret_cast<float*>(P(i_patch_b));
    d->pos = reinterpret_cast<uint16_t*>(P(i_pos));
    d->merger_w = reinterpret_cast<float*>(P(i_mw));
    d->merger_b = reinterpret_cast<float*>(P(i_mb));
    d->lp0_w = reinterpret_cast<uint16_t*>(P(i_l0w));
    d->lp0_b = reinterpret_cast<float*>(P(i_l0b));
    d->lp2_w = reinterpret_cast<uint16_t*>(P(i_l2w));
    d->lp2_b = reinterpret_cast<float*>(P(i_l2b));
    for (const BI& b : bi)
        d->blk.push_back({reinterpret_cast<float*>(P(b.n1w)), reinterpret_cast<float*>(P(b.n1b)), reinterpret_cast<float*>(P(b.n2w)), reinterpret_cast<float*>(P(b.n2b)),
                          reinterpret_cast<float*>(P(b.qkv_b)), reinterpret_cast<float*>(P(b.proj_b)), reinterpret_cast<float*>(P(b.fc1_b)), reinterpret_cast<float*>(P(b.fc2_b)),
                          reinterpret_cast<uint16_t*>(P(b.qkv_w)), reinterpret_cast<uint16_t*>(P(b.proj_w)), reinterpret_cast<uint16_t*>(P(b.fc1_w)), reinterpret_cast<uint16_t*>(P(b.fc2_w))});
    d_ = d;
    return true;
}

bool VisionGpu::encode(const PreparedImage& img, std::vector<float>& out, std::string& err, VisionCheckpoints* ck, VisionGpuStats* st) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto t0 = std::chrono::steady_clock::now();
    const bool was_loaded = d_ != nullptr;
    if (!load_locked(err)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    busy_ = true;
    struct Done { VisionGpu* g; ~Done() { g->busy_ = false; g->last_use_ = std::chrono::steady_clock::now(); g->cv_.notify_all(); } } done{this};
    const VisionCfg& c = cfg_;
    if (c.head_dim() != AHD || c.hidden % 4 || c.ffn % 4 || img.gh % c.merge || img.gw % c.merge || img.pix.empty()) { err = "vision gpu: unsupported geometry"; return false; }
    if (!cuok(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
    const int S = img.gh * img.gw, D = c.hidden, F = c.ffn, H = c.heads, PV = c.patch_vals(), T = S / (c.merge * c.merge), MD = c.merged_dim(), O = c.out_dim, M2 = c.merge, gh = img.gh, gw = img.gw;
    // activations for this picture: x, h, att, qkv (the pixels live in its first columns before it is used), the MLP chunk, the projector output
    const size_t n_x = static_cast<size_t>(S) * D, n_qkv = static_cast<size_t>(S) * 3 * D, n_mlp = static_cast<size_t>(std::min(S, kMlpRows)) * F, n_p0 = static_cast<size_t>(T) * O;
    const int np = std::max(gh, gw), nf = AHD / 4;
    const size_t extra = static_cast<size_t>(S) * (2 * 4 + 4 * 4 + 4 * 4) + static_cast<size_t>(np) * nf * 8;   // prow / pcol, position-grid indices and weights, rope tables
    const size_t total_f = n_x * 3 + n_qkv + n_mlp + n_p0;                                                      // x, h, att (also the projector's hidden), qkv, mlp chunk, out
    if (d_->bytes + total_f * 4 + extra > kBudgetBytes) {   // refused before anything is allocated: the planner gave the encoder kBudgetBytes, and an allocation that fails on a full card can wedge the queue
        err = "vision gpu: this picture needs " + std::to_string((total_f * 4 + extra) >> 20) + " MiB of activations on top of the " + std::to_string(d_->bytes >> 20) + " MiB of weights, the encoder's device memory budget is " +
              std::to_string(kBudgetBytes >> 20) + " MiB";
        return false;
    }
    float* buf = nullptr;
    char* aux = nullptr;
    if (!cuok(cudaMalloc(reinterpret_cast<void**>(&buf), total_f * 4), "cudaMalloc (vision activations)", err)) return false;
    if (!cuok(cudaMalloc(reinterpret_cast<void**>(&aux), extra), "cudaMalloc (vision tables)", err)) { cudaFree(buf); return false; }
    struct Free { float* b; char* a; ~Free() { cudaFree(b); cudaFree(a); } } fr_{buf, aux};
    float *x = buf, *h = x + n_x, *att = h + n_x, *qkv = att + n_x, *mlp = qkv + n_qkv, *dout = mlp + n_mlp;
    float* pix = qkv;                 // [S, PV]: used by the patch embedding only, before qkv is first written
    float* p0 = att;                  // [T, O] = S x 640 floats <= S x 1152: the attention output is dead when the projector runs
    int* prow = reinterpret_cast<int*>(aux);
    int* pcol = prow + S;
    int* pidx = pcol + S;             // [S, 4]
    float* pw = reinterpret_cast<float*>(pidx + static_cast<size_t>(S) * 4);   // [S, 4]
    float* cs = pw + static_cast<size_t>(S) * 4;
    float* sn = cs + static_cast<size_t>(np) * nf;
    {   // the tables the kernels read (double on the host, like the CPU encoder)
        std::vector<int> hr(static_cast<size_t>(S)), hc(static_cast<size_t>(S)), hi4(static_cast<size_t>(S) * 4);
        std::vector<float> hw4(static_cast<size_t>(S) * 4), hcs(static_cast<size_t>(np) * nf), hsn(static_cast<size_t>(np) * nf);
        const int side = c.pos_side;
        auto lin = [&](int i, int n, double& idx, int& fl, int& ce, double& d) {
            idx = n > 1 ? i * (static_cast<double>(side - 1) / (n - 1)) : 0.0;
            fl = static_cast<int>(idx);
            ce = std::min(fl + 1, side - 1);
            d = idx - fl;
        };
        for (int br = 0; br < gh / M2; ++br)
            for (int bc = 0; bc < gw / M2; ++bc)
                for (int dy = 0; dy < M2; ++dy)
                    for (int dx = 0; dx < M2; ++dx) {
                        const size_t i = ((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx;
                        const int row = br * M2 + dy, col = bc * M2 + dx;
                        hr[i] = row;
                        hc[i] = col;
                        double hiv, wiv, dh, dw;
                        int hf, hcc, wf, wc;
                        lin(row, gh, hiv, hf, hcc, dh);
                        lin(col, gw, wiv, wf, wc, dw);
                        hi4[i * 4 + 0] = hf * side + wf;
                        hi4[i * 4 + 1] = hf * side + wc;
                        hi4[i * 4 + 2] = hcc * side + wf;
                        hi4[i * 4 + 3] = hcc * side + wc;
                        hw4[i * 4 + 0] = static_cast<float>(1 - dh - (dw - dh * dw));   // w00
                        hw4[i * 4 + 1] = static_cast<float>(dw - dh * dw);              // w01
                        hw4[i * 4 + 2] = static_cast<float>(dh - dh * dw);              // w10
                        hw4[i * 4 + 3] = static_cast<float>(dh * dw);                   // w11
                    }
        const int half = AHD / 2;
        for (int p = 0; p < np; ++p)
            for (int f = 0; f < nf; ++f) {
                const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * f) / half);
                hcs[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::cos(p * inv));
                hsn[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::sin(p * inv));
            }
        cudaMemcpy(prow, hr.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pcol, hc.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pidx, hi4.data(), hi4.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pw, hw4.data(), hw4.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(cs, hcs.data(), hcs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(sn, hsn.data(), hsn.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pix, img.pix.data(), static_cast<size_t>(S) * PV * 4, cudaMemcpyHostToDevice);
    }
    cudaStream_t s = nullptr;
    const Dev& W = *d_;
    auto fetch = [&](std::vector<float>& v, const float* dp, size_t n) { v.resize(n); cudaMemcpy(v.data(), dp, n * 4, cudaMemcpyDeviceToHost); };
    try {
        gemm(s, S, D, PV, pix, PV, W.patch_w, true, PV, W.patch_b, x, D, false);
        pos_embed(s, x, W.pos, pidx, pw, S, D);
        if (ck) fetch(ck->embed, x, n_x);
        const float scale = 1.0f / std::sqrt(static_cast<float>(AHD));
        for (int il = 0; il < c.depth; ++il) {
            const Dev::Blk& B = W.blk[static_cast<size_t>(il)];
            layernorm(s, x, B.n1w, B.n1b, h, S, D, c.eps);
            gemm(s, S, 3 * D, D, h, D, B.qkv_w, true, D, B.qkv_b, qkv, 3 * D, false);
            rope(s, qkv, prow, pcol, cs, sn, S, H, AHD, D);
            attention(s, qkv, att, S, H, D, scale);
            gemm(s, S, D, D, att, D, B.proj_w, true, D, B.proj_b, x, D, true);
            layernorm(s, x, B.n2w, B.n2b, h, S, D, c.eps);
            for (int r0 = 0; r0 < S; r0 += kMlpRows) {   // fc1 -> GELU -> fc2 in row chunks (the intermediate is S x 4304 floats otherwise)
                const int rn = std::min(kMlpRows, S - r0);
                gemm(s, rn, F, D, h + static_cast<size_t>(r0) * D, D, B.fc1_w, true, D, B.fc1_b, mlp, F, false);
                gelu(s, mlp, static_cast<size_t>(rn) * F, false);
                gemm(s, rn, D, F, mlp, F, B.fc2_w, true, F, B.fc2_b, x + static_cast<size_t>(r0) * D, D, true);
            }
            if (ck && (il == 0 || il == 13 || il == 26)) fetch(il == 0 ? ck->blk0 : il == 13 ? ck->blk13 : ck->blk26, x, n_x);
        }
        layernorm(s, x, W.merger_w, W.merger_b, h, S, D, c.eps);
        if (ck) fetch(ck->merged, h, n_x);
        gemm(s, T, O, MD, h, MD, W.lp0_w, true, MD, W.lp0_b, p0, O, false);
        gelu(s, p0, n_p0, true);
        gemm(s, T, O, O, p0, O, W.lp2_w, true, O, W.lp2_b, dout, O, false);
        out.resize(n_p0);
        cudaMemcpy(out.data(), dout, n_p0 * 4, cudaMemcpyDeviceToHost);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { err = std::string("vision gpu: ") + cudaGetErrorString(e); return false; }
    } catch (const std::exception& ex) {
        err = std::string("vision gpu: ") + ex.what();
        return false;
    }
    if (st) {
        const auto t2 = std::chrono::steady_clock::now();
        st->upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st->encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        st->weight_bytes = d_->bytes;
        st->scratch_bytes = total_f * 4 + extra;
        st->uploaded_now = !was_loaded;
    }
    return true;
}

}  // namespace strata::ling32
