// engine/src/dsv41/sycl/ds4_sycl_vision.dp.cpp
// 100% Cleanroom Intel Arc SYCL implementation of strata::ds4::VisionTower (ds4_vision.cuh).
// Supports GPU encoding on >= 24 GiB discrete cards (Arc Pro B70 32 GiB) & UMA, with streamed BF16 weights.

#include "ds4_sycl_rt.hpp"
#include "ds4_vision.cuh"
#include "compat/cublas_v2.h"
#include "compat/cuda_runtime.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::ds4 {
namespace {

#define VK(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            err = std::string("vision: ") + #call + ": " + cudaGetErrorString(e_);    \
            return false;                                                             \
        }                                                                             \
    } while (0)
#define VB(call)                                                                                      \
    do {                                                                                              \
        cublasStatus_t e_ = (call);                                                                   \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                            \
            err = std::string("vision: ") + #call + ": SYCL BLAS status " + std::to_string((int) e_); \
            return false;                                                                             \
        }                                                                                             \
    } while (0)

constexpr int kT = 256;
constexpr int kWarps = kT / 32;
constexpr int kSmT = 256;
constexpr int kSmPer = 40;  // up to 10240 keys
constexpr size_t kWs = 16u << 20;

inline int cdiv(int a, int b) { return (a + b - 1) / b; }
inline float bf(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t bfr(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void cpu_gemm_bf16(const uint16_t* W, int ldw, const float* x, int ldx, float* y, int ldy,
                   int rows, int in, int out, int nthr) {
    auto worker = [&](int t0, int t1) {
        for (int o = t0; o < t1; ++o) {
            const uint16_t* wr = W + static_cast<size_t>(o) * ldw;
            for (int r = 0; r < rows; ++r) {
                const float* xr = x + static_cast<size_t>(r) * ldx;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int k = 0;
                for (; k + 4 <= in; k += 4) {
                    s0 += xr[k + 0] * host_bf16_to_f32(wr[k + 0]);
                    s1 += xr[k + 1] * host_bf16_to_f32(wr[k + 1]);
                    s2 += xr[k + 2] * host_bf16_to_f32(wr[k + 2]);
                    s3 += xr[k + 3] * host_bf16_to_f32(wr[k + 3]);
                }
                float sum = (s0 + s1) + (s2 + s3);
                for (; k < in; ++k) sum += xr[k] * host_bf16_to_f32(wr[k]);
                y[static_cast<size_t>(r) * ldy + o] = sum;
            }
        }
    };
    const int nt = std::max(1, std::min(nthr, out));
    if (nt == 1) {
        worker(0, out);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        const int a = static_cast<int>(static_cast<int64_t>(out) * t / nt);
        const int b = static_cast<int>(static_cast<int64_t>(out) * (t + 1) / nt);
        ths.emplace_back(worker, a, b);
    }
    for (auto& th : ths) th.join();
}

inline float sg_red(sycl::sub_group sg, float v, bool is_max) {
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) {
        const float u = sycl::permute_group_by_xor(sg, v, o);
        v = is_max ? sycl::fmax(v, u) : (v + u);
    }
    return v;
}

inline float wg_red(sycl::nd_item<1> it, sycl::sub_group sg, float v, bool is_max, float* red) {
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int w = static_cast<int>(sg.get_group_linear_id());
    v = sg_red(sg, v, is_max);
    if (lane == 0) red[w] = v;
    it.barrier(sycl::access::fence_space::local_space);
    if (w == 0) {
        float tv = (lane < kWarps) ? red[lane] : (is_max ? -FLT_MAX : 0.0f);
        tv = sg_red(sg, tv, is_max);
        if (lane == 0) red[0] = tv;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const float r = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    return r;
}

bool gemm(cublasHandle_t h, const uint16_t* W, int ldw, const uint16_t* x, int ldx, void* y, cudaDataType yt, int ldy,
          int rows, int in, int out, float alpha, std::string& err) {
    const float beta = 0.0f;
    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, W, CUDA_R_16BF, ldw, x, CUDA_R_16BF, ldx, &beta,
                    y, yt, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return true;
}

void launch_patchify(sycl::queue& q, const uint8_t* rgb, int width, int gw, int p, int N, uint16_t* out) {
    const int pp = p * p, dim = 3 * pp;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * kT, kT), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        for (int e = tid; e < dim; e += kT) {
            const int c = e / pp, r = e % pp;
            const int y = (i / gw) * p + r / p, x = (i % gw) * p + r % p;
            const float u = static_cast<float>(rgb[(static_cast<size_t>(y) * width + x) * 3 + c]);
            out[static_cast<size_t>(i) * dim + e] = bfr(((u / 255.0f) - 0.5f) / 0.5f);
        }
    });
}

void launch_add_rows(sycl::queue& q, float* x, const float* y, int ldy, const uint16_t* bias, int rows, int dim) {
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kT, kT), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        for (int e = tid; e < dim; e += kT) {
            float v = x[static_cast<size_t>(r) * dim + e];
            if (y != nullptr) v += y[static_cast<size_t>(r) * ldy + e];
            if (bias != nullptr) v += bf(bias[e]);
            x[static_cast<size_t>(r) * dim + e] = v;
        }
    });
}

void launch_rmsnorm(sycl::queue& q, const float* x, const uint16_t* w, int rows, int dim, float eps, uint16_t* out) {
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kT, kT),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int r = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const float* xr = x + static_cast<size_t>(r) * dim;
                float ss = 0.0f;
                for (int e = tid; e < dim; e += kT) ss += xr[e] * xr[e];
                ss = wg_red(it, sg, ss, false, red.get_multi_ptr<sycl::access::decorated::no>().get());
                const float rs = sycl::rsqrt(ss / static_cast<float>(dim) + eps);
                for (int e = tid; e < dim; e += kT)
                    out[static_cast<size_t>(r) * dim + e] = bfr(bf(w[e]) * (xr[e] * rs));
            });
    });
}

void launch_qkv_rope(sycl::queue& q, const float* y, const uint16_t* bias, int r0, int nr, int gw,
                     const float* inv_freq, int heads, int hd, uint16_t* qkv) {
    const int dim = heads * hd, half = hd / 2, nf = hd / 4;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nr) * kT, kT), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int gr = r0 + r, row = gr / gw, col = gr % gw;
        const float* yr = y + static_cast<size_t>(r) * 3 * dim;
        uint16_t* o = qkv + static_cast<size_t>(gr) * 3 * dim;
        for (int i = tid; i < 2 * heads * half; i += kT) {
            const int base = (i / half) * hd, d = i % half;
            const float x1 = bf(bfr(yr[base + d] + bf(bias[base + d])));
            const float x2 = bf(bfr(yr[base + d + half] + bf(bias[base + d + half])));
            const float ang = static_cast<float>((d < nf) ? row : col) * inv_freq[d % nf];
            const float sn = sycl::sin(ang), cs = sycl::cos(ang);
            o[base + d] = bfr(x1 * cs - x2 * sn);
            o[base + d + half] = bfr(x2 * cs + x1 * sn);
        }
        for (int e = 2 * dim + tid; e < 3 * dim; e += kT) o[e] = bfr(yr[e] + bf(bias[e]));
    });
}

void launch_softmax(sycl::queue& q, const float* s, int rows, int n, uint16_t* p) {
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kSmT, kSmT),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int r = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const float* sr = s + static_cast<size_t>(r) * n;
                uint16_t* pr = p + static_cast<size_t>(r) * n;
                float m = -FLT_MAX;
                for (int e = tid; e < n; e += kSmT) m = sycl::fmax(m, sr[e]);
                float* rp = red.get_multi_ptr<sycl::access::decorated::no>().get();
                m = wg_red(it, sg, m, true, rp);
                float sum = 0.0f;
                for (int e = tid; e < n; e += kSmT) sum += sycl::exp(sr[e] - m);
                const float inv = 1.0f / wg_red(it, sg, sum, false, rp);
                for (int e = tid; e < n; e += kSmT) pr[e] = bfr(sycl::exp(sr[e] - m) * inv);
            });
    });
}

void launch_silu_mul(sycl::queue& q, const float* y, int rows, int inter, uint16_t* mid) {
    const size_t gx = static_cast<size_t>(cdiv(inter, kT)) * kT;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), gx), sycl::range<2>(1, kT)),
        [=](sycl::nd_item<2> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= inter) return;
            const float gt = bf(bfr(y[static_cast<size_t>(r) * 2 * inter + e]));
            const float up = bf(bfr(y[static_cast<size_t>(r) * 2 * inter + inter + e]));
            mid[static_cast<size_t>(r) * inter + e] = bfr(bf(bfr(gt / (1.0f + sycl::exp(-gt)))) * up);
        });
}

void launch_unfold(sycl::queue& q, const uint16_t* xn, int gh, int gw, int m, int dim, int L, int lw, uint16_t* un) {
    const int mm = m * m;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(L) * kT, kT), [=](sycl::nd_item<1> it) {
        const int l = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int bi = l / lw, bj = l % lw;
        for (int f = tid; f < dim * mm; f += kT) {
            const int c = f / mm, k = f % mm, y = bi * m + k / m, x = bj * m + k % m;
            un[static_cast<size_t>(l) * dim * mm + f] =
                (y < gh && x < gw) ? xn[(static_cast<size_t>(y) * gw + x) * dim + c] : uint16_t(0);
        }
    });
}

void launch_bias_act(sycl::queue& q, const float* y, const uint16_t* bias, int rows, int n, int gelu, uint16_t* out) {
    const size_t gx = static_cast<size_t>(cdiv(n, kT)) * kT;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), gx), sycl::range<2>(1, kT)),
        [=](sycl::nd_item<2> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= n) return;
            float v = bf(bfr(y[static_cast<size_t>(r) * n + e] + bf(bias[e])));
            if (gelu) v = 0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752f));
            out[static_cast<size_t>(r) * n + e] = bfr(v);
        });
}

}  // namespace

template <class T>
bool VisionTower::dalloc(T*& p, size_t n, std::string& err) {
    void* v = nullptr;
    const size_t b = (n * sizeof(T) + 255) / 256 * 256;
    if (arena_ != nullptr) {
        if (arena_used_ + b > arena_cap_) {
            err = "vision: lent room too small";
            return false;
        }
        p = reinterpret_cast<T*>(arena_ + arena_used_);
        arena_used_ += b;
        dev_bytes_ += b;
        return true;
    }
    if (cudaMalloc(&v, b) != cudaSuccess) {
        err = "vision: cudaMalloc failed";
        return false;
    }
    dallocs_.push_back(v);
    dev_bytes_ += b;
    p = static_cast<T*>(v);
    return true;
}

VisionTower::~VisionTower() { release(); }

void VisionTower::free_device() {
    if (at_ < 0) return;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(at_);
    for (int i = 0; i < 2; ++i) {
        if (copied_[i]) cudaEventDestroy(static_cast<cudaEvent_t>(copied_[i]));
        if (used_[i]) cudaEventDestroy(static_cast<cudaEvent_t>(used_[i]));
        copied_[i] = used_[i] = nullptr;
    }
    if (blas_) cublasDestroy(static_cast<cublasHandle_t>(blas_));
    if (st_) cudaStreamDestroy(static_cast<cudaStream_t>(st_));
    if (cs_) cudaStreamDestroy(static_cast<cudaStream_t>(cs_));
    if (lent_) cudaDeviceSynchronize();
    for (void* p : dallocs_) cudaFree(p);
    cudaSetDevice(cur);
    blas_ = st_ = cs_ = nullptr;
    dallocs_.clear();
    if (lent_) {
        arena_ = nullptr;
        arena_cap_ = arena_used_ = 0;
        lent_ = false;
        if (give_back_) give_back_();
    }
    pe_w_ = pe_b_ = norm_ = al1_b_ = al2_b_ = nullptr;
    for (auto* v : {&n1_, &n2_, &bqkv_, &bo_})
        for (uint16_t*& q : *v) q = nullptr;
    rgb_ = nullptr;
    patch_ = xn_ = qkv_ = o_ = mid_ = p_ = un_ = a16_ = outb_ = nullptr;
    x_ = y_ = s_ = inv_freq_ = nullptr;
    slot_[0] = slot_[1] = nullptr;
    ws_ = nullptr;
    ready_ = false;
}

void VisionTower::release_device() {
    if (lazy_ && ready_) free_device();
}

void VisionTower::release() {
    if (at_ >= 0) {
        free_device();
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(at_);
        if (host_) cudaFreeHost(host_);
        cudaSetDevice(cur);
    }
    host_ = nullptr;
    host_cpu_.clear();
    host_cpu_.shrink_to_fit();
    small_host_.clear();
    small_host_.shrink_to_fit();
    smalls_.clear();
    n1_.clear();
    n2_.clear();
    bqkv_.clear();
    bo_.clear();
    n1_off_.clear();
    n2_off_.clear();
    bqkv_off_.clear();
    bo_off_.clear();
    cpu_mode_ = false;
    lazy_ = false;
    dev_ = at_ = -1;
    dev_bytes_ = 0;
}

bool VisionTower::load(const VisionGeo& g, int device, const Reader& read, std::string& err, int64_t lazy_reserve_mib,
                       bool cpu_mode) {
    release();
    g_ = g;
    cpu_mode_ = cpu_mode;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = g.heads > 0 ? g.dim / g.heads : 0;
    if (g.layers <= 0 || hd * g.heads != D || hd % 4 != 0 || P <= 0 || M <= 0 || g.max_tokens < 5) {
        err = "vision: geometry not covered";
        return false;
    }
    int cells = 0;
    for (int h = 1; h <= g.max_tokens - 2; ++h) {
        const int w = (g.max_tokens - 2) / h - 1;
        if (w >= 1) cells = std::max(cells, h * w);
    }
    cells_ = cells;
    max_n_ = cells * M * M;
    if (max_n_ > kSmT * kSmPer) {
        err = "vision: image patches exceed attention cap";
        return false;
    }
    if (!cpu_mode_) {
        cudaSetDevice(device);
        at_ = device;
    } else {
        at_ = -1;
    }
    dev_bytes_ = 0;

    struct Want { std::string name; std::vector<int64_t> shape; };
    std::vector<Want> want = {
        {"vision.patch_embed.proj.weight", {D, 3 * P * P}},
        {"vision.patch_embed.proj.bias", {D}},
        {"vision.norm.weight", {D}},
        {"aligner.w1.weight", {g.out, static_cast<int64_t>(D) * M * M}},
        {"aligner.w1.bias", {g.out}},
        {"aligner.w2.weight", {g.out, g.out}},
        {"aligner.w2.bias", {g.out}}
    };
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        want.push_back({B + "norm1.weight", {D}});
        want.push_back({B + "norm2.weight", {D}});
        want.push_back({B + "attn.wqkv.weight", {3 * D, D}});
        want.push_back({B + "attn.wqkv.bias", {3 * D}});
        want.push_back({B + "attn.wo.weight", {D, D}});
        want.push_back({B + "attn.wo.bias", {D}});
        want.push_back({B + "mlp.w1.weight", {2 * I, D}});
        want.push_back({B + "mlp.w2.weight", {D, I}});
    }
    for (const Want& w : want) {
        std::vector<int64_t> s;
        if (!read(w.name, s, nullptr) || s != w.shape) {
            err = "vision: tensor missing or shape mismatch: " + w.name;
            return false;
        }
    }
    block_n_ = static_cast<size_t>(3) * D * D + static_cast<size_t>(D) * D +
               static_cast<size_t>(2) * I * D + static_cast<size_t>(D) * I;
    al1_off_ = block_n_ * g.layers;
    al2_off_ = al1_off_ + static_cast<size_t>(g.out) * D * M * M;
    const size_t host_n = al2_off_ + static_cast<size_t>(g.out) * g.out;
    uint16_t* wbuf = nullptr;
    if (cpu_mode_) {
        host_cpu_.resize(host_n);
        wbuf = host_cpu_.data();
    } else {
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_), host_n * 2, cudaHostAllocDefault) != cudaSuccess) {
            host_ = nullptr;
            err = "vision: host memory allocation failed";
            return false;
        }
        wbuf = host_;
    }
    std::vector<int64_t> s;
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        uint16_t* b = wbuf + static_cast<size_t>(l) * block_n_;
        if (!read(B + "attn.wqkv.weight", s, b) ||
            !read(B + "attn.wo.weight", s, b + static_cast<size_t>(3) * D * D) ||
            !read(B + "mlp.w1.weight", s, b + static_cast<size_t>(4) * D * D) ||
            !read(B + "mlp.w2.weight", s, b + static_cast<size_t>(4) * D * D + static_cast<size_t>(2) * I * D)) {
            err = "vision: block read failed";
            return false;
        }
    }
    if (!read("aligner.w1.weight", s, wbuf + al1_off_) || !read("aligner.w2.weight", s, wbuf + al2_off_)) {
        err = "vision: aligner read failed";
        return false;
    }
    n1_.assign(g.layers, nullptr);
    n2_.assign(g.layers, nullptr);
    bqkv_.assign(g.layers, nullptr);
    bo_.assign(g.layers, nullptr);
    n1_off_.assign(g.layers, 0);
    n2_off_.assign(g.layers, 0);
    bqkv_off_.assign(g.layers, 0);
    bo_off_.assign(g.layers, 0);
    smalls_.clear();
    small_host_.clear();
    auto stage = [&](const std::string& name, size_t n, uint16_t** slot, size_t* off_out) -> bool {
        const size_t off = small_host_.size();
        small_host_.resize(off + n);
        std::vector<int64_t> sh;
        if (!read(name, sh, small_host_.data() + off)) {
            err = "vision: read failed: " + name;
            return false;
        }
        if (off_out) *off_out = off;
        smalls_.push_back({slot, off, n});
        return true;
    };
    bool ok = stage("vision.patch_embed.proj.weight", static_cast<size_t>(D) * 3 * P * P, &pe_w_, &pe_w_off_) &&
              stage("vision.patch_embed.proj.bias", D, &pe_b_, &pe_b_off_) &&
              stage("vision.norm.weight", D, &norm_, &norm_off_) &&
              stage("aligner.w1.bias", g.out, &al1_b_, &al1_b_off_) &&
              stage("aligner.w2.bias", g.out, &al2_b_, &al2_b_off_);
    for (int l = 0; l < g.layers && ok; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        ok = stage(B + "norm1.weight", D, &n1_[l], &n1_off_[l]) &&
             stage(B + "norm2.weight", D, &n2_[l], &n2_off_[l]) &&
             stage(B + "attn.wqkv.bias", 3 * D, &bqkv_[l], &bqkv_off_[l]) &&
             stage(B + "attn.wo.bias", D, &bo_[l], &bo_off_[l]);
    }
    if (!ok) return false;
    if (cpu_mode_) {
        dev_ = -1;
        lazy_ = false;
        dev_bytes_ = 0;
        need_bytes_ = 0;
        return true;
    }
    if (lazy_reserve_mib >= 0) {
        const int L = cells_, hd = D / g.heads;
        const int rb_e = 2048;
        const int qb_e = std::max(16, static_cast<int>((48u << 20) / (static_cast<size_t>(max_n_) * 4)) / 16 * 16);
        const size_t slot_e = std::max(block_n_, static_cast<size_t>(1) << 22);
        const size_t y_n = static_cast<size_t>(rb_e) * std::max({3 * D, 2 * I, D});
        const size_t qkv_n = std::max({static_cast<size_t>(max_n_) * 3 * D,
                                       static_cast<size_t>(max_n_) * 3 * P * P + ((static_cast<size_t>(max_n_) * 3 * P * P + 1) / 2),
                                       static_cast<size_t>(L) * D * M * M + static_cast<size_t>(2) * L * g.out});
        auto a256 = [](size_t b) { return (b + 255u) & ~static_cast<size_t>(255u); };
        size_t tot = a256(small_host_.size() * 2) + a256(static_cast<size_t>(hd / 4) * 4);
        tot += a256(static_cast<size_t>(max_n_) * D * sizeof(float)) + a256(static_cast<size_t>(max_n_) * D * sizeof(uint16_t));
        tot += a256(qkv_n * sizeof(uint16_t)) + a256(y_n * sizeof(float)) + a256(static_cast<size_t>(max_n_) * D * sizeof(uint16_t));
        tot += a256(static_cast<size_t>(rb_e) * I * sizeof(uint16_t)) + a256(static_cast<size_t>(qb_e) * max_n_ * sizeof(float));
        tot += a256(static_cast<size_t>(qb_e) * max_n_ * sizeof(uint16_t)) + 2 * a256(slot_e * sizeof(uint16_t)) + a256(kWs);
        dev_ = device;
        lazy_ = true;
        need_bytes_ = tot + (4ull << 20);
        dev_bytes_ = need_bytes_;
        return true;
    }
    if (!acquire(err)) return false;
    dev_ = device;
    lazy_ = false;
    need_bytes_ = dev_bytes_;
    return true;
}

bool VisionTower::acquire(std::string& err) {
    if (ready_) return true;
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads;
    cudaSetDevice(at_);
    dev_bytes_ = 0;
    auto fail = [&]() {
        free_device();
        (void) cudaGetLastError();
        return false;
    };
    for (const Small& sm : smalls_) {
        if (!dalloc(*sm.slot, sm.n, err)) return fail();
        if (cudaMemcpy(*sm.slot, small_host_.data() + sm.off, sm.n * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail();
    }
    {
        const int nf = hd / 4;
        std::vector<float> f(static_cast<size_t>(nf));
        for (int i = 0; i < nf; ++i) f[static_cast<size_t>(i)] = 1.0f / std::pow(g.theta, static_cast<float>(2 * i) / static_cast<float>(hd / 2));
        if (!dalloc(inv_freq_, nf, err)) return fail();
        if (cudaMemcpy(inv_freq_, f.data(), static_cast<size_t>(nf) * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail();
    }
    const int L = cells_;
    rb_ = 2048;
    qb_ = std::max(16, static_cast<int>((48u << 20) / (static_cast<size_t>(max_n_) * 4)) / 16 * 16);
    slot_n_ = std::max(block_n_, static_cast<size_t>(1) << 22);
    const size_t y_n = static_cast<size_t>(rb_) * std::max({3 * D, 2 * I, D});
    const size_t qkv_n = std::max({
        static_cast<size_t>(max_n_) * 3 * D,
        static_cast<size_t>(max_n_) * 3 * P * P + (static_cast<size_t>(max_n_) * 3 * P * P + 1) / 2,
        static_cast<size_t>(L) * D * M * M + static_cast<size_t>(2) * L * g.out
    });
    const bool ok = dalloc(x_, static_cast<size_t>(max_n_) * D, err) &&
                    dalloc(xn_, static_cast<size_t>(max_n_) * D, err) &&
                    dalloc(qkv_, qkv_n, err) && dalloc(y_, y_n, err) &&
                    dalloc(o_, static_cast<size_t>(max_n_) * D, err) &&
                    dalloc(mid_, static_cast<size_t>(rb_) * I, err) &&
                    dalloc(s_, static_cast<size_t>(qb_) * max_n_, err) &&
                    dalloc(p_, static_cast<size_t>(qb_) * max_n_, err) &&
                    dalloc(slot_[0], slot_n_, err) && dalloc(slot_[1], slot_n_, err) &&
                    dalloc(ws_, kWs, err);
    if (!ok) return fail();
    patch_ = qkv_;
    rgb_ = reinterpret_cast<uint8_t*>(qkv_ + static_cast<size_t>(max_n_) * 3 * P * P);
    un_ = qkv_;
    a16_ = un_ + static_cast<size_t>(L) * D * M * M;
    outb_ = a16_ + static_cast<size_t>(L) * g.out;

    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return fail();
    blas_ = h;
    cudaStream_t st = nullptr, cs = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return fail();
    st_ = st;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) return fail();
    cs_ = cs;
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(h, ws_, kWs) != CUBLAS_STATUS_SUCCESS)
        return fail();
    for (int i = 0; i < 2; ++i) {
        cudaEvent_t a = nullptr, b = nullptr;
        if (cudaEventCreateWithFlags(&a, cudaEventDisableTiming) != cudaSuccess) return fail();
        copied_[i] = a;
        if (cudaEventCreateWithFlags(&b, cudaEventDisableTiming) != cudaSuccess) return fail();
        used_[i] = b;
    }
    ready_ = true;
    return true;
}

bool VisionTower::encode_cpu(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                             std::string& err) {
    if (host_cpu_.empty()) {
        err = "vision: CPU tower not loaded";
        return false;
    }
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    if (width <= 0 || height <= 0 || (width % P) != 0 || (height % P) != 0) {
        err = "vision: image dimensions must be multiples of patch size";
        return false;
    }
    const int gh = height / P, gw = width / P, N = gh * gw;
    n_h = cdiv(gh, M);
    n_w = cdiv(gw, M);
    const int L = n_h * n_w;
    if (N > max_n_ || n_h * (n_w + 1) + 2 > g.max_tokens) {
        err = "vision: image exceeds max_tokens";
        return false;
    }
    const int nthr = static_cast<int>(std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency())));
    const int nf = hd / 4;
    std::vector<float> inv_freq(static_cast<size_t>(nf));
    for (int i = 0; i < nf; ++i) inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(g.theta, static_cast<float>(2 * i) / static_cast<float>(hd / 2));

    auto rmsnorm = [&](const std::vector<float>& x, const uint16_t* w, std::vector<float>& out) {
        out.resize(static_cast<size_t>(N) * D);
        for (int r = 0; r < N; ++r) {
            const float* xr = x.data() + static_cast<size_t>(r) * D;
            float* orow = out.data() + static_cast<size_t>(r) * D;
            float ss = 0.0f;
            for (int e = 0; e < D; ++e) ss += xr[e] * xr[e];
            const float rs = 1.0f / std::sqrt(ss / static_cast<float>(D) + g.eps);
            for (int e = 0; e < D; ++e) orow[e] = host_bf16_to_f32(host_f32_to_bf16(host_bf16_to_f32(w[e]) * (xr[e] * rs)));
        }
    };

    const int pp = P * P, pdim = 3 * pp;
    std::vector<float> patches(static_cast<size_t>(N) * pdim);
    for (int i = 0; i < N; ++i) {
        const int py = (i / gw) * P, px = (i % gw) * P;
        for (int e = 0; e < pdim; ++e) {
            const int c = e / pp, r = e % pp;
            const float u = static_cast<float>(rgb[(static_cast<size_t>(py + r / P) * width + (px + r % P)) * 3 + c]);
            patches[static_cast<size_t>(i) * pdim + e] = host_bf16_to_f32(host_f32_to_bf16((u / 255.0f - 0.5f) / 0.5f));
        }
    }
    std::vector<float> x(static_cast<size_t>(N) * D), xn(static_cast<size_t>(N) * D), qkv(static_cast<size_t>(N) * H3), o(static_cast<size_t>(N) * D);
    std::vector<float> y(static_cast<size_t>(N) * std::max({H3, 2 * I, D})), mid(static_cast<size_t>(N) * I);
    cpu_gemm_bf16(small_host_.data() + pe_w_off_, pdim, patches.data(), pdim, x.data(), D, N, pdim, D, nthr);
    const uint16_t* pe_b = small_host_.data() + pe_b_off_;
    for (int r = 0; r < N; ++r)
        for (int e = 0; e < D; ++e) x[static_cast<size_t>(r) * D + e] += host_bf16_to_f32(pe_b[e]);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int l = 0; l < g.layers; ++l) {
        const uint16_t* wqkv = host_cpu_.data() + static_cast<size_t>(l) * block_n_;
        const uint16_t* wo = wqkv + static_cast<size_t>(H3) * D;
        const uint16_t* w1 = wo + static_cast<size_t>(D) * D;
        const uint16_t* w2 = w1 + static_cast<size_t>(2) * I * D;
        const uint16_t* n1 = small_host_.data() + n1_off_[l];
        const uint16_t* n2 = small_host_.data() + n2_off_[l];
        const uint16_t* bqkv = small_host_.data() + bqkv_off_[l];
        const uint16_t* bo = small_host_.data() + bo_off_[l];

        rmsnorm(x, n1, xn);
        cpu_gemm_bf16(wqkv, D, xn.data(), D, y.data(), H3, N, D, H3, nthr);
        const int half = hd / 2;
        for (int r = 0; r < N; ++r) {
            const int row = r / gw, col = r % gw;
            const float* yr = y.data() + static_cast<size_t>(r) * H3;
            float* qo = qkv.data() + static_cast<size_t>(r) * H3;
            for (int i = 0; i < 2 * g.heads * half; ++i) {
                const int base = (i / half) * hd, d = i % half;
                const float x1 = host_bf16_to_f32(host_f32_to_bf16(yr[base + d] + host_bf16_to_f32(bqkv[base + d])));
                const float x2 = host_bf16_to_f32(host_f32_to_bf16(yr[base + d + half] + host_bf16_to_f32(bqkv[base + d + half])));
                const float ang = static_cast<float>(d < nf ? row : col) * inv_freq[static_cast<size_t>(d % nf)];
                const float sn = std::sin(ang), cs = std::cos(ang);
                qo[base + d] = host_bf16_to_f32(host_f32_to_bf16(x1 * cs - x2 * sn));
                qo[base + d + half] = host_bf16_to_f32(host_f32_to_bf16(x2 * cs + x1 * sn));
            }
            for (int e = 2 * D; e < H3; ++e) qo[e] = host_bf16_to_f32(host_f32_to_bf16(yr[e] + host_bf16_to_f32(bqkv[e])));
        }
        auto attn_worker = [&](int h0, int h1) {
            std::vector<float> scores(static_cast<size_t>(N));
            for (int hh = h0; hh < h1; ++hh) {
                for (int q = 0; q < N; ++q) {
                    const float* qp = qkv.data() + static_cast<size_t>(q) * H3 + hh * hd;
                    float mx = -FLT_MAX;
                    for (int k = 0; k < N; ++k) {
                        const float* kp = qkv.data() + static_cast<size_t>(k) * H3 + D + hh * hd;
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                        dot *= scale;
                        scores[static_cast<size_t>(k)] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < N; ++k) {
                        scores[static_cast<size_t>(k)] = std::exp(scores[static_cast<size_t>(k)] - mx);
                        sum += scores[static_cast<size_t>(k)];
                    }
                    const float inv = 1.0f / sum;
                    for (int k = 0; k < N; ++k) scores[static_cast<size_t>(k)] = host_bf16_to_f32(host_f32_to_bf16(scores[static_cast<size_t>(k)] * inv));
                    float* op = o.data() + static_cast<size_t>(q) * D + hh * hd;
                    for (int d = 0; d < hd; ++d) op[d] = 0.0f;
                    for (int k = 0; k < N; ++k) {
                        const float p = scores[static_cast<size_t>(k)];
                        const float* vp = qkv.data() + static_cast<size_t>(k) * H3 + 2 * D + hh * hd;
                        for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
                    }
                    for (int d = 0; d < hd; ++d) op[d] = host_bf16_to_f32(host_f32_to_bf16(op[d]));
                }
            }
        };
        {
            const int nt = std::min(nthr, g.heads);
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) ths.emplace_back(attn_worker, g.heads * t / nt, g.heads * (t + 1) / nt);
            for (auto& th : ths) th.join();
        }
        cpu_gemm_bf16(wo, D, o.data(), D, y.data(), D, N, D, D, nthr);
        for (int r = 0; r < N; ++r)
            for (int e = 0; e < D; ++e) x[static_cast<size_t>(r) * D + e] += y[static_cast<size_t>(r) * D + e] + host_bf16_to_f32(bo[e]);

        rmsnorm(x, n2, xn);
        cpu_gemm_bf16(w1, D, xn.data(), D, y.data(), 2 * I, N, D, 2 * I, nthr);
        for (int r = 0; r < N; ++r) {
            const float* yr = y.data() + static_cast<size_t>(r) * 2 * I;
            float* mr = mid.data() + static_cast<size_t>(r) * I;
            for (int e = 0; e < I; ++e) {
                const float gt = host_bf16_to_f32(host_f32_to_bf16(yr[e]));
                const float up = host_bf16_to_f32(host_f32_to_bf16(yr[I + e]));
                const float sg = host_bf16_to_f32(host_f32_to_bf16(gt / (1.0f + std::exp(-gt))));
                mr[e] = host_bf16_to_f32(host_f32_to_bf16(sg * up));
            }
        }
        cpu_gemm_bf16(w2, I, mid.data(), I, y.data(), D, N, I, D, nthr);
        for (int r = 0; r < N; ++r)
            for (int e = 0; e < D; ++e) x[static_cast<size_t>(r) * D + e] += y[static_cast<size_t>(r) * D + e];
    }

    rmsnorm(x, small_host_.data() + norm_off_, xn);
    const int mm = M * M, in1 = D * mm;
    std::vector<float> un(static_cast<size_t>(L) * in1, 0.0f);
    for (int l = 0; l < L; ++l) {
        const int bi = l / n_w, bj = l % n_w;
        for (int f = 0; f < in1; ++f) {
            const int c = f / mm, k = f % mm, yy = bi * M + k / M, xx = bj * M + k % M;
            if (yy < gh && xx < gw) un[static_cast<size_t>(l) * in1 + f] = xn[(static_cast<size_t>(yy) * gw + xx) * D + c];
        }
    }
    std::vector<float> a1(static_cast<size_t>(L) * g.out), a2(static_cast<size_t>(L) * g.out);
    cpu_gemm_bf16(host_cpu_.data() + al1_off_, in1, un.data(), in1, a1.data(), g.out, L, in1, g.out, nthr);
    const uint16_t* al1_b = small_host_.data() + al1_b_off_;
    for (int r = 0; r < L; ++r)
        for (int e = 0; e < g.out; ++e) {
            float v = host_bf16_to_f32(host_f32_to_bf16(a1[static_cast<size_t>(r) * g.out + e] + host_bf16_to_f32(al1_b[e])));
            v = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f));
            a1[static_cast<size_t>(r) * g.out + e] = host_bf16_to_f32(host_f32_to_bf16(v));
        }
    cpu_gemm_bf16(host_cpu_.data() + al2_off_, g.out, a1.data(), g.out, a2.data(), g.out, L, g.out, g.out, nthr);
    const uint16_t* al2_b = small_host_.data() + al2_b_off_;
    rows.resize(static_cast<size_t>(L) * g.out);
    for (int r = 0; r < L; ++r)
        for (int e = 0; e < g.out; ++e) {
            const float v = host_bf16_to_f32(host_f32_to_bf16(a2[static_cast<size_t>(r) * g.out + e] + host_bf16_to_f32(al2_b[e])));
            rows[static_cast<size_t>(r) * g.out + e] = host_f32_to_bf16(v);
        }
    return true;
}

bool VisionTower::encode(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                         std::string& err) {
    if (cpu_mode_) return encode_cpu(rgb, width, height, rows, n_h, n_w, err);
    if (dev_ < 0) { err = "vision: not loaded"; return false; }
    for (int tries = 0; !ready_; ++tries) {
        if (acquire(err)) break;
        if (lend_ && !lent_) {
            std::string e2;
            uint8_t* base = nullptr;
            const size_t cap = need_bytes_ + 4096;
            if (lend_(cap, base, e2)) {
                arena_ = base; arena_cap_ = cap; arena_used_ = 0; lent_ = true;
                std::string e3;
                if (acquire(e3)) break;
                err = e3;
                if (lent_) { arena_ = nullptr; lent_ = false; if (give_back_) give_back_(); }
            }
        }
        if (tries >= 2) {
            if (host_ != nullptr) {
                std::fprintf(stderr, "ds4(sycl): GPU vision could not acquire %.0f MiB (%s); falling back to CPU vision\n",
                             static_cast<double>(need_bytes_) / 1048576.0, err.c_str());
                const size_t host_n = al2_off_ + static_cast<size_t>(g_.out) * static_cast<size_t>(g_.out);
                if (host_cpu_.empty()) {
                    host_cpu_.resize(host_n);
                    std::memcpy(host_cpu_.data(), host_, host_n * sizeof(uint16_t));
                }
                std::string cerr;
                if (encode_cpu(rgb, width, height, rows, n_h, n_w, cerr)) {
                    err.clear();
                    return true;
                }
                err = cerr;
            }
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    if (width <= 0 || height <= 0 || (width % P) != 0 || (height % P) != 0) {
        err = "vision: image dimensions must be multiples of patch size";
        return false;
    }
    const int gh = height / P, gw = width / P, N = gh * gw;
    n_h = cdiv(gh, M);
    n_w = cdiv(gw, M);
    const int L = n_h * n_w;
    if (N > max_n_ || n_h * (n_w + 1) + 2 > g.max_tokens) {
        err = "vision: image exceeds max_tokens";
        return false;
    }
    cudaSetDevice(dev_);
    cublasHandle_t h = static_cast<cublasHandle_t>(blas_);
    cudaStream_t s = static_cast<cudaStream_t>(st_), cs = static_cast<cudaStream_t>(cs_);
    auto& q = sycl_rt::queue_from_stream(s);

    std::vector<Piece> pcs;
    for (int l = 0; l < g.layers; ++l) pcs.push_back({host_ + static_cast<size_t>(l) * block_n_, block_n_});
    const int in1 = D * M * M;
    const int r1 = static_cast<int>(std::min<size_t>(g.out, slot_n_ / in1));
    const int r2 = static_cast<int>(std::min<size_t>(g.out, slot_n_ / g.out));
    for (int o0 = 0; o0 < g.out; o0 += r1)
        pcs.push_back({host_ + al1_off_ + static_cast<size_t>(o0) * in1, static_cast<size_t>(std::min(r1, g.out - o0)) * in1});
    for (int o0 = 0; o0 < g.out; o0 += r2)
        pcs.push_back({host_ + al2_off_ + static_cast<size_t>(o0) * g.out, static_cast<size_t>(std::min(r2, g.out - o0)) * g.out});

    auto fetch = [&](size_t i) -> bool {
        const int k = static_cast<int>(i % 2);
        VK(cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(used_[k]), 0));
        VK(cudaMemcpyAsync(slot_[k], pcs[i].host, pcs[i].n * 2, cudaMemcpyHostToDevice, cs));
        VK(cudaEventRecord(static_cast<cudaEvent_t>(copied_[k]), cs));
        return true;
    };
    size_t pi = 0;
    auto take = [&]() -> const uint16_t* {
        const int k = static_cast<int>(pi % 2);
        if (pi + 1 < pcs.size() && !fetch(pi + 1)) return nullptr;
        if (cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(copied_[k]), 0) != cudaSuccess) return nullptr;
        return slot_[k];
    };
    auto done = [&]() {
        cudaEventRecord(static_cast<cudaEvent_t>(used_[pi % 2]), s);
        ++pi;
    };
    if (!fetch(0)) return false;

    VK(cudaMemcpyAsync(rgb_, rgb, static_cast<size_t>(N) * 3 * P * P, cudaMemcpyHostToDevice, s));
    launch_patchify(q, rgb_, width, gw, P, N, patch_);
    if (!gemm(h, pe_w_, 3 * P * P, patch_, 3 * P * P, x_, CUDA_R_32F, D, N, 3 * P * P, D, 1.0f, err)) return false;
    launch_add_rows(q, x_, nullptr, 0, pe_b_, N, D);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int qb = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(N), static_cast<size_t>(qb_) * max_n_ / static_cast<size_t>(N))));
    for (int l = 0; l < g.layers; ++l) {
        const uint16_t* wqkv = take();
        if (!wqkv) return false;
        const uint16_t* wo = wqkv + static_cast<size_t>(H3) * D;
        const uint16_t* w1 = wo + static_cast<size_t>(D) * D;
        const uint16_t* w2 = w1 + static_cast<size_t>(2) * I * D;
        launch_rmsnorm(q, x_, n1_[l], N, D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, wqkv, D, xn_ + static_cast<size_t>(r0) * D, D, y_, CUDA_R_32F, H3, nr, D, H3, 1.0f, err)) return false;
            launch_qkv_rope(q, y_, bqkv_[l], r0, nr, gw, inv_freq_, g.heads, hd, qkv_);
        }
        for (int q0 = 0; q0 < N; q0 += qb) {
            const int nq = std::min(qb, N - q0);
            const float one = 1.0f, zero = 0.0f;
            for (int hh = 0; hh < g.heads; ++hh) {
                VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, hd, &scale, qkv_ + D + hh * hd, CUDA_R_16BF, H3,
                                qkv_ + static_cast<size_t>(q0) * H3 + hh * hd, CUDA_R_16BF, H3, &zero, s_, CUDA_R_32F, N,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                launch_softmax(q, s_, nq, N, p_);
                VB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, N, &one, qkv_ + 2 * D + hh * hd, CUDA_R_16BF, H3,
                                p_, CUDA_R_16BF, N, &zero, o_ + hh * hd, CUDA_R_16BF, D, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
            }
            if (!gemm(h, wo, D, o_, D, y_, CUDA_R_32F, D, nq, D, D, 1.0f, err)) return false;
            launch_add_rows(q, x_ + static_cast<size_t>(q0) * D, y_, D, bo_[l], nq, D);
        }
        launch_rmsnorm(q, x_, n2_[l], N, D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, w1, D, xn_ + static_cast<size_t>(r0) * D, D, y_, CUDA_R_32F, 2 * I, nr, D, 2 * I, 1.0f, err)) return false;
            launch_silu_mul(q, y_, nr, I, mid_);
            if (!gemm(h, w2, I, mid_, I, y_, CUDA_R_32F, D, nr, I, D, 1.0f, err)) return false;
            launch_add_rows(q, x_ + static_cast<size_t>(r0) * D, y_, D, nullptr, nr, D);
        }
        done();
    }
    launch_rmsnorm(q, x_, norm_, N, D, g.eps, xn_);
    launch_unfold(q, xn_, gh, gw, M, D, L, n_w, un_);
    for (int o0 = 0; o0 < g.out; o0 += r1) {
        const uint16_t* w = take();
        if (!w) return false;
        if (!gemm(h, w, in1, un_, in1, y_ + o0, CUDA_R_32F, g.out, L, in1, std::min(r1, g.out - o0), 1.0f, err)) return false;
        done();
    }
    launch_bias_act(q, y_, al1_b_, L, g.out, 1, a16_);
    for (int o0 = 0; o0 < g.out; o0 += r2) {
        const uint16_t* w = take();
        if (!w) return false;
        if (!gemm(h, w, g.out, a16_, g.out, y_ + o0, CUDA_R_32F, g.out, L, g.out, std::min(r2, g.out - o0), 1.0f, err)) return false;
        done();
    }
    launch_bias_act(q, y_, al2_b_, L, g.out, 0, outb_);
    rows.resize(static_cast<size_t>(L) * g.out);
    VK(cudaMemcpyAsync(rows.data(), outb_, rows.size() * 2, cudaMemcpyDeviceToHost, s));
    VK(cudaStreamSynchronize(s));
    return true;
}

}  // namespace strata::ds4
