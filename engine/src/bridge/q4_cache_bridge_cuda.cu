// src/bridge/q4_cache_bridge_cuda.cu - the GDN state map of Strata Cache Bridge on CUDA: every
// S'_{l,qh,u} = sum_v A_{l,qh,u,v} S_{s(l),qh,v} B_{l,qh,u,v} of a handoff as two launches of one batched GEMM kernel
// (T = A S for every live (l, qh, u, v); then S' = sum_v T_v B_v for every (l, qh, u)), reading and writing the
// states in place in either cache layout (q4_cache_bridge.hpp).  Built only when CUDA is enabled.
#include "strata/bridge/q4_cache_bridge.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace strata::bridge {
namespace {

constexpr int kTile = 64, kTk = 16, kThreads = 256;

struct BatchArgs {
    const float* const* x;   // [jobs * maxv]
    const float* const* y;   // [jobs * maxv]
    float* const* c;         // [jobs]
    const int* nv;           // [jobs]
    int maxv, M, N, K, ldx, ldy, ldc;
};

// C_job = sum_{v < nv[job]} X_{job,v} (M x K, row stride ldx) * Y_{job,v} (K x N, row stride ldy); C row stride ldc.
// One 64 x 64 output tile per block, 4 x 4 outputs per thread, FP32 FMA.
__global__ void __launch_bounds__(kThreads) k_batched_gemm(BatchArgs a) {
    __shared__ float xs[kTk][kTile + 4];
    __shared__ float ys[kTk][kTile + 4];
    const int job = blockIdx.z, m0 = blockIdx.y * kTile, n0 = blockIdx.x * kTile;
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    float acc[4][4] = {};
    const int nv = a.nv[job];
    for (int v = 0; v < nv; ++v) {
        const float* X = a.x[job * a.maxv + v];
        const float* Y = a.y[job * a.maxv + v];
        for (int k0 = 0; k0 < a.K; k0 += kTk) {
#pragma unroll
            for (int i = 0; i < (kTile * kTk) / kThreads; ++i) {
                const int e = tid + i * kThreads;
                const int mm = e / kTk, kk = e % kTk, gm = m0 + mm, gk = k0 + kk;
                xs[kk][mm] = (gm < a.M && gk < a.K) ? X[(size_t) gm * a.ldx + gk] : 0.0f;
                const int k2 = e / kTile, nn = e % kTile, gk2 = k0 + k2, gn = n0 + nn;
                ys[k2][nn] = (gk2 < a.K && gn < a.N) ? Y[(size_t) gk2 * a.ldy + gn] : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < kTk; ++kk) {
                float xa[4], yb[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) xa[i] = xs[kk][ty * 4 + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) yb[j] = ys[kk][tx * 4 + j];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xa[i], yb[j], acc[i][j]);
            }
            __syncthreads();
        }
    }
    float* C = a.c[job];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= a.M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn < a.N) C[(size_t) gm * a.ldc + gn] = acc[i][j];
        }
    }
}

bool cuda_ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <class T>
bool dev_alloc(T*& p, size_t n, std::string* err) {
    return cuda_ok(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T) + 16), "cudaMalloc", err);
}

}  // namespace

struct GdnDeviceBridge {
    HybridGeometry src, dst;
    std::vector<uint32_t> gdn_src;
    float* a = nullptr;    // every layer's A, as the file holds it
    float* b = nullptr;
    float* tmp = nullptr;  // one dk_dst x dv_src product per live block
    size_t na = 0, nb = 0, ntmp = 0;
    // live blocks (l, qh, u, v) in order; jobs of the second pass are (l, qh, u)
    struct Live {
        uint32_t l, qh, u, v;
        size_t blk;   // index of the block in the layer's A / B
    };
    std::vector<Live> live;
    std::vector<std::vector<int>> live_of_job;   // indices into live
    // pointer tables (host staging + device)
    std::vector<const float*> hx1, hy1, hx2, hy2;
    std::vector<float*> hc1, hc2;
    std::vector<int> hnv1, hnv2;
    const float** dx1 = nullptr;
    const float** dy1 = nullptr;
    const float** dx2 = nullptr;
    const float** dy2 = nullptr;
    float** dc1 = nullptr;
    float** dc2 = nullptr;
    int* dnv1 = nullptr;
    int* dnv2 = nullptr;
    int maxv = 1;
};

GdnDeviceBridge* gdn_device_create(const CacheBridge& br, std::string* err) {
    auto d = new GdnDeviceBridge();
    d->src = br.src();
    d->dst = br.dst();
    const HybridGeometry &S = d->src, &D = d->dst;
    const uint32_t hk = D.gdn_hk, vt = D.vpk(), vs = S.vpk();
    d->maxv = static_cast<int>(vs);
    d->na = static_cast<size_t>(D.gdn_dk) * S.gdn_dk;
    d->nb = static_cast<size_t>(S.gdn_dv) * D.gdn_dv;
    const size_t blocks = static_cast<size_t>(hk) * vt * vs;
    d->gdn_src.resize(D.n_gdn);
    for (uint32_t l = 0; l < D.n_gdn; ++l) d->gdn_src[l] = br.gdn_source(l);
    d->live_of_job.resize(static_cast<size_t>(D.n_gdn) * hk * vt);
    for (uint32_t l = 0; l < D.n_gdn; ++l)
        for (uint32_t qh = 0; qh < hk; ++qh)
            for (uint32_t u = 0; u < vt; ++u)
                for (uint32_t v = 0; v < vs; ++v)
                    if (br.gdn_block_live(l, qh, u, v)) {
                        d->live_of_job[(static_cast<size_t>(l) * hk + qh) * vt + u].push_back(static_cast<int>(d->live.size()));
                        d->live.push_back({l, qh, u, v, (static_cast<size_t>(qh) * vt + u) * vs + v});
                    }
    d->ntmp = static_cast<size_t>(D.gdn_dk) * S.gdn_dv;
    const size_t jobs2 = d->live_of_job.size(), jobs1 = d->live.size();
    bool ok = dev_alloc(d->a, std::max<size_t>(1, D.n_gdn * blocks * d->na), err) &&
              dev_alloc(d->b, std::max<size_t>(1, D.n_gdn * blocks * d->nb), err) &&
              dev_alloc(d->tmp, std::max<size_t>(1, jobs1 * d->ntmp), err) && dev_alloc(d->dx1, std::max<size_t>(1, jobs1), err) &&
              dev_alloc(d->dy1, std::max<size_t>(1, jobs1), err) && dev_alloc(d->dc1, std::max<size_t>(1, jobs1), err) &&
              dev_alloc(d->dnv1, std::max<size_t>(1, jobs1), err) && dev_alloc(d->dx2, jobs2 * vs, err) &&
              dev_alloc(d->dy2, jobs2 * vs, err) && dev_alloc(d->dc2, jobs2, err) && dev_alloc(d->dnv2, jobs2, err);
    for (uint32_t l = 0; ok && l < D.n_gdn; ++l) {
        ok = cuda_ok(cudaMemcpy(d->a + l * blocks * d->na, br.gdn_a(l), blocks * d->na * sizeof(float), cudaMemcpyHostToDevice), "upload A", err) &&
             cuda_ok(cudaMemcpy(d->b + l * blocks * d->nb, br.gdn_b(l), blocks * d->nb * sizeof(float), cudaMemcpyHostToDevice), "upload B", err);
    }
    if (!ok) {
        gdn_device_destroy(d);
        return nullptr;
    }
    // fixed parts of the tables
    d->hx1.resize(jobs1);
    d->hy1.resize(jobs1);
    d->hc1.resize(jobs1);
    d->hnv1.assign(jobs1, 1);
    for (size_t i = 0; i < jobs1; ++i) {
        const auto& lv = d->live[i];
        d->hx1[i] = d->a + (lv.l * blocks + lv.blk) * d->na;
        d->hc1[i] = d->tmp + i * d->ntmp;
    }
    d->hx2.assign(jobs2 * vs, nullptr);
    d->hy2.assign(jobs2 * vs, nullptr);
    d->hc2.assign(jobs2, nullptr);
    d->hnv2.assign(jobs2, 0);
    for (size_t j = 0; j < jobs2; ++j) {
        const auto& lj = d->live_of_job[j];
        d->hnv2[j] = static_cast<int>(lj.size());
        for (size_t k = 0; k < lj.size(); ++k) {
            const auto& lv = d->live[static_cast<size_t>(lj[k])];
            d->hx2[j * vs + k] = d->tmp + static_cast<size_t>(lj[k]) * d->ntmp;
            d->hy2[j * vs + k] = d->b + (lv.l * blocks + lv.blk) * d->nb;
        }
    }
    ok = cuda_ok(cudaMemcpy(d->dx1, d->hx1.data(), jobs1 * sizeof(void*), cudaMemcpyHostToDevice), "tables", err) &&
         cuda_ok(cudaMemcpy(d->dc1, d->hc1.data(), jobs1 * sizeof(void*), cudaMemcpyHostToDevice), "tables", err) &&
         cuda_ok(cudaMemcpy(d->dnv1, d->hnv1.data(), jobs1 * sizeof(int), cudaMemcpyHostToDevice), "tables", err) &&
         cuda_ok(cudaMemcpy(d->dx2, d->hx2.data(), jobs2 * vs * sizeof(void*), cudaMemcpyHostToDevice), "tables", err) &&
         cuda_ok(cudaMemcpy(d->dy2, d->hy2.data(), jobs2 * vs * sizeof(void*), cudaMemcpyHostToDevice), "tables", err) &&
         cuda_ok(cudaMemcpy(d->dnv2, d->hnv2.data(), jobs2 * sizeof(int), cudaMemcpyHostToDevice), "tables", err);
    if (!ok) {
        gdn_device_destroy(d);
        return nullptr;
    }
    return d;
}

void gdn_device_destroy(GdnDeviceBridge* d) {
    if (!d) return;
    for (void* p : {static_cast<void*>(d->a), static_cast<void*>(d->b), static_cast<void*>(d->tmp), static_cast<void*>(d->dx1),
                    static_cast<void*>(d->dy1), static_cast<void*>(d->dc1), static_cast<void*>(d->dnv1), static_cast<void*>(d->dx2),
                    static_cast<void*>(d->dy2), static_cast<void*>(d->dc2), static_cast<void*>(d->dnv2)})
        if (p) cudaFree(p);
    delete d;
}

bool gdn_device_translate(GdnDeviceBridge* d, const float* const* d_src, GdnCacheLayout sl, float* const* d_dst,
                          GdnCacheLayout dl, void* stream_, std::string* err) {
    if (!d || !d_src || !d_dst) {
        if (err) *err = "null argument";
        return false;
    }
    const HybridGeometry &S = d->src, &D = d->dst;
    if (!D.n_gdn) return true;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    const uint32_t hk = D.gdn_hk, vt = D.vpk(), vs = S.vpk();
    for (size_t i = 0; i < d->live.size(); ++i) {
        const auto& lv = d->live[i];
        const GdnHeadView hv = gdn_head_view(S, sl.order, gdn_physical_head(sl.pairing, hk, vs, lv.qh, lv.v));
        d->hy1[i] = d_src[d->gdn_src[lv.l]] + hv.offset;
    }
    for (uint32_t l = 0; l < D.n_gdn; ++l)
        for (uint32_t qh = 0; qh < hk; ++qh)
            for (uint32_t u = 0; u < vt; ++u) {
                const GdnHeadView ov = gdn_head_view(D, dl.order, gdn_physical_head(dl.pairing, hk, vt, qh, u));
                d->hc2[(static_cast<size_t>(l) * hk + qh) * vt + u] = d_dst[l] + ov.offset;
            }
    const size_t jobs1 = d->live.size(), jobs2 = d->live_of_job.size();
    if (jobs1 && !cuda_ok(cudaMemcpyAsync(d->dy1, d->hy1.data(), jobs1 * sizeof(void*), cudaMemcpyHostToDevice, stream), "tables", err))
        return false;
    if (!cuda_ok(cudaMemcpyAsync(d->dc2, d->hc2.data(), jobs2 * sizeof(void*), cudaMemcpyHostToDevice, stream), "tables", err))
        return false;
    const int lds = static_cast<int>(gdn_head_view(S, sl.order, 0).row_stride);
    const int ldd = static_cast<int>(gdn_head_view(D, dl.order, 0).row_stride);
    if (jobs1) {
        BatchArgs a{d->dx1, d->dy1, d->dc1, d->dnv1, 1, static_cast<int>(D.gdn_dk), static_cast<int>(S.gdn_dv), static_cast<int>(S.gdn_dk),
                    static_cast<int>(S.gdn_dk), lds, static_cast<int>(S.gdn_dv)};
        const dim3 grid((a.N + kTile - 1) / kTile, (a.M + kTile - 1) / kTile, static_cast<unsigned>(jobs1));
        k_batched_gemm<<<grid, kThreads, 0, stream>>>(a);
    }
    BatchArgs b{d->dx2, d->dy2, d->dc2, d->dnv2, static_cast<int>(vs), static_cast<int>(D.gdn_dk), static_cast<int>(D.gdn_dv),
                static_cast<int>(S.gdn_dv), static_cast<int>(S.gdn_dv), static_cast<int>(D.gdn_dv), ldd};
    const dim3 grid2((b.N + kTile - 1) / kTile, (b.M + kTile - 1) / kTile, static_cast<unsigned>(jobs2));
    k_batched_gemm<<<grid2, kThreads, 0, stream>>>(b);
    return cuda_ok(cudaGetLastError(), "k_batched_gemm launch", err);
}

}  // namespace strata::bridge
