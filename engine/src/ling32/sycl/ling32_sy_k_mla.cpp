// src/ling32/sycl/ling32_sy_k_mla.cpp - absorbed MLA on SYCL: mla_prep (latent RMSNorm + cache write + rotary), mla_qabs, mla_attn (online softmax over the latent cache), mla_out, embed_override.
// Port of the "original" per-head attention path of ling32_layers.cu (engine option mla_kernel = 0).  Latent cache formats: fp32 (default) and fp16.  Not here: the Q8 / f16x2 / study (emul_*) caches
// and mla_attn_fast / mla_exp_* (stay aborting stubs in ling32_sy_todo.cpp; the engine takes them only for --mla-kernel / --mla-prefill options).
// The rotary angles are computed on the HOST in double precision (as the CUDA kernel does on the device, which Intel GPUs have no hardware for) into a float (cos, sin) table, once per (theta, rope).
#include "ling32_sy.hpp"

#include <cfloat>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace strata::ling32::gpu {
namespace {

inline float bf16f(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float ldc(const void* c, size_t i, int f32) { return f32 ? static_cast<const float*>(c)[i] : sy::h2f(static_cast<const uint16_t*>(c)[i]); }
inline void stc(void* c, size_t i, float v, int f32) {
    if (f32) static_cast<float*>(c)[i] = v;
    else static_cast<uint16_t*>(c)[i] = sy::f2h(v);
}

inline float block_sum(const sy::Blk& b, float v, float* sm) {
    const int lane = b.lane(), w = b.warp(), nw = (b.bdim() + 31) >> 5;
    v = sy::warp_sum_xor(b, v);
    b.sync();
    if (lane == 0) sm[w] = v;
    b.sync();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : 0.0f;
        r = sy::warp_sum_xor(b, r);
        if (lane == 0) sm[32] = r;
    }
    b.sync();
    return sm[32];
}
inline float block_max(const sy::Blk& b, float v, float* sm) {
    const int lane = b.lane(), w = b.warp(), nw = (b.bdim() + 31) >> 5;
    for (int o = 16; o >= 1; o >>= 1) v = sycl::fmax(v, b.shfl_xor(v, o));
    b.sync();
    if (lane == 0) sm[w] = v;
    b.sync();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : -FLT_MAX;
        for (int o = 16; o >= 1; o >>= 1) r = sycl::fmax(r, b.shfl_xor(r, o));
        if (lane == 0) sm[32] = r;
    }
    b.sync();
    return sm[32];
}

// ---- rotary table: entry [pos][j] = (cos, sin) of pair j at position pos (double angle on the host, like rope_pair of the CUDA kernel)
struct RopeTab {
    float* dev = nullptr;   // float2 [npos][rope/2]
    int npos = 0;
};
constexpr int kRopeMargin = 65536;   // positions beyond max_ctx (a text tail after pictures shifts the angle position; M-RoPE triples are small)
RopeTab& rope_table(double theta, int rope, int rope_f32, int max_ctx) {
    static std::mutex mu;
    static std::map<std::tuple<double, int, int, int, int>, RopeTab> tabs;
    std::lock_guard<std::mutex> g(mu);
    const auto key = std::make_tuple(theta, rope, rope_f32, max_ctx, strata::sy::cur_dev());
    auto it = tabs.find(key);
    if (it != tabs.end()) return it->second;
    RopeTab t;
    t.npos = max_ctx + 2 * kRopeMargin;   // positions -kRopeMargin .. max_ctx + kRopeMargin - 1 (picture positions can be negative after a rope delta)
    const int np = rope / 2;
    std::vector<float> h(static_cast<size_t>(t.npos) * np * 2);
    for (int j = 0; j < np; ++j) {
        if (rope_f32) {
            const float inv = 1.0f / std::pow(static_cast<float>(theta), static_cast<float>(2 * j) / static_cast<float>(rope));
            for (int p = 0; p < t.npos; ++p) {
                const float a = static_cast<float>(p - kRopeMargin) * inv;
                h[(static_cast<size_t>(p) * np + j) * 2] = std::cos(a);
                h[(static_cast<size_t>(p) * np + j) * 2 + 1] = std::sin(a);
            }
        } else {
            const double inv = std::pow(theta, -2.0 * j / static_cast<double>(rope));
            for (int p = 0; p < t.npos; ++p) {
                const double a = std::fmod(static_cast<double>(p - kRopeMargin) * inv, 6.283185307179586);
                h[(static_cast<size_t>(p) * np + j) * 2] = std::cos(static_cast<float>(a));
                h[(static_cast<size_t>(p) * np + j) * 2 + 1] = std::sin(static_cast<float>(a));
            }
        }
    }
    if (cudaMalloc(reinterpret_cast<void**>(&t.dev), h.size() * sizeof(float)) != cudaSuccess || cudaMemcpy(t.dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "ling32 (SYCL): cannot allocate the rotary table (%zu bytes)\n", h.size() * sizeof(float));
        std::abort();
    }
    return tabs.emplace(key, t).first->second;
}

void check_mla_fmt(LatentFmt fmt, int emul_lat, int emul_pe) {
    if ((fmt != LatentFmt::F32 && fmt != LatentFmt::F16) || (fmt == LatentFmt::F32 && (emul_lat || emul_pe)) || (fmt == LatentFmt::F16 && (emul_lat || emul_pe))) {
        std::fprintf(stderr, "ling32 (SYCL): only the fp32 and fp16 latent caches are implemented (--latent f32 | f16)\n");
        std::abort();
    }
}

}  // namespace

void mla_prep(float* q, const float* ckv, int cs, const float* ln, void* cache, const int* d_pos0, int N, int H, int nope, int rope, int kv_lora, double theta, float eps, LatentFmt fmt,
              int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) {
    check_mla_fmt(fmt, emul_lat, emul_pe);
    const RopeTab& rt = rope_table(theta, rope, rope_f32 ? 1 : 0, max_ctx);
    const float* tab = rt.dev;
    const int npos = rt.npos, np = rope / 2;
    const int cache_f32 = fmt == LatentFmt::F32;
    sy::launch(s, N * (1 + H), 256, 40 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        const int t = b.bid() % N, by = b.bid() / N, pos = *d_pos0 + t, W = kv_lora + rope;
        const int rtext = pos + (d_rdelta ? *d_rdelta : 0);
        auto rpos = [&](int j) { return d_mpos ? d_mpos[t * 3 + (j < 24 ? (j % 2 == 0 ? 1 : 2) : 0)] : rtext; };
        auto cossin = [&](int j, float& c, float& sn) {
            int p = rpos(j) + kRopeMargin;
            p = p < 0 ? 0 : (p >= npos ? npos - 1 : p);
            c = tab[(static_cast<size_t>(p) * np + j) * 2];
            sn = tab[(static_cast<size_t>(p) * np + j) * 2 + 1];
        };
        if (by > 0) {   // blocks 1..H: the rotary part of head (by - 1)'s query
            const int h = by - 1;
            float* qh = q + static_cast<size_t>(t) * H * (nope + rope) + h * (nope + rope) + nope;
            for (int j = b.tid(); j < np; j += b.bdim()) {
                float c, sn;
                cossin(j, c, sn);
                float* p = qh + 2 * j;
                const float xe = p[0], xo = p[1];
                p[0] = xe * c - xo * sn;
                p[1] = xo * c + xe * sn;
            }
            return;
        }
        const float* cr = ckv + static_cast<size_t>(t) * cs;
        float ss = 0.0f;
        for (int i = b.tid(); i < kv_lora; i += b.bdim()) ss += cr[i] * cr[i];
        ss = block_sum(b, ss, sm);
        const float r = 1.0f / sycl::sqrt(ss / static_cast<float>(kv_lora) + eps);
        const size_t cl = static_cast<size_t>(pos) * W;
        for (int i = b.tid(); i < kv_lora; i += b.bdim()) stc(cache, cl + i, cr[i] * r * ln[i], cache_f32);
        for (int j = b.tid(); j < np; j += b.bdim()) {
            float c, sn;
            cossin(j, c, sn);
            const float xe = cr[kv_lora + 2 * j], xo = cr[kv_lora + 2 * j + 1];
            stc(cache, cl + kv_lora + 2 * j, xe * c - xo * sn, cache_f32);
            stc(cache, cl + kv_lora + 2 * j + 1, xo * c + xe * sn, cache_f32);
        }
    });
}

void mla_prep_old(const float*, int, const float*, void*, const int*, int, int, int, int, double, float, int, int, int, bool, cudaStream_t, const int*, const int*) {
    std::fprintf(stderr, "ling32 (SYCL): --age-mix (study) is not implemented\n");
    std::abort();
}

void embed_override(float* x, const float* emb, const uint8_t* flag, int N, int D, cudaStream_t s) {
    sy::launch(s, N, 256, 0, [=](sy::Blk b, char*) {
        const int t = b.bid();
        if (!flag[t]) return;
        for (int i = b.tid(); i < D; i += b.bdim()) x[static_cast<size_t>(t) * D + i] = emb[static_cast<size_t>(t) * D + i];
    });
}

// q_abs[t][h][k] = sum_d q_nope[t][h][d] * wk_b[h][d][k].  grid (N*H, ceil(kv_lora / 128)), block 128
void mla_qabs(const float* q, const uint16_t* wk_b, float* qabs, int N, int H, int nope, int rope, int kv_lora, cudaStream_t s) {
    const int gx = N * H, gy = (kv_lora + 127) / 128;
    sy::launch(s, gx * gy, 128, nope * sizeof(float), [=](sy::Blk b, char* smem) {
        float* qs = reinterpret_cast<float*>(smem);
        const int th = b.bid() % gx, by = b.bid() / gx, h = th % H;
        for (int d = b.tid(); d < nope; d += b.bdim()) qs[d] = q[static_cast<size_t>(th) * (nope + rope) + d];
        b.sync();
        const int k = by * b.bdim() + b.tid();
        if (k < kv_lora) {
            float acc = 0.0f;
            for (int d = 0; d < nope; ++d) acc += qs[d] * bf16f(wk_b[(static_cast<size_t>(h) * nope + d) * kv_lora + k]);
            qabs[static_cast<size_t>(th) * kv_lora + k] = acc;
        }
    });
}

// (L32-SY-MLA: this is now mla_attn_orig; mla_attn itself is the dispatcher in ling32_sy_k_mla_fd.cpp)
// absorbed attention over the latent cache (online softmax, 256 keys per step).  grid (N, H), block 256; smem (kv_lora + rope + 256) floats
void mla_attn_orig(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, bool cache_f32_b, cudaStream_t s) {
    constexpr int kAttBlk = 256;
    const int cache_f32 = cache_f32_b ? 1 : 0;
    const size_t smem = (static_cast<size_t>(kv_lora) + rope + kAttBlk + 40) * sizeof(float);
    sy::launch(s, N * H, kAttBlk, smem, [=](sy::Blk b, char* smemp) {
        float* qa = reinterpret_cast<float*>(smemp);
        float* qp = qa + kv_lora;
        float* pr = qp + rope;
        float* sm = pr + kAttBlk;
        const int t = b.bid() % N, h = b.bid() / N, th = t * H + h, W = kv_lora + rope, L = *d_pos0 + t + 1;
        const int tid = b.tid();
        for (int k = tid; k < kv_lora; k += kAttBlk) qa[k] = qabs[static_cast<size_t>(th) * kv_lora + k];
        for (int i = tid; i < rope; i += kAttBlk) qp[i] = q[static_cast<size_t>(th) * (nope + rope) + nope + i];
        b.sync();
        constexpr int kMaxAcc = 2;   // kv_lora <= 512
        float acc[kMaxAcc] = {0.0f, 0.0f};
        float m = -FLT_MAX, l = 0.0f;
        for (int j0 = 0; j0 < L; j0 += kAttBlk) {
            const int n = sycl::min(kAttBlk, L - j0);
            float sc = -FLT_MAX;
            if (tid < n) {
                const size_t row = static_cast<size_t>(j0 + tid) * W;
                float a = 0.0f;
                for (int k = 0; k < kv_lora; ++k) a += qa[k] * ldc(cache, row + k, cache_f32);
                for (int i = 0; i < rope; ++i) a += qp[i] * ldc(cache, row + kv_lora + i, cache_f32);
                sc = a * scale;
            }
            const float cm = block_max(b, sc, sm);
            const float mn = sycl::fmax(m, cm);
            const float corr = sycl::exp(m - mn);
            const float p = tid < n ? sycl::exp(sc - mn) : 0.0f;
            pr[tid] = p;
            const float ps = block_sum(b, p, sm);   // also the barrier that publishes pr
            l = l * corr + ps;
            for (int r = 0; r < kMaxAcc; ++r) acc[r] *= corr;
            m = mn;
            for (int r = 0; r < kMaxAcc; ++r) {
                const int k = tid + r * kAttBlk;
                if (k < kv_lora) {
                    float a = 0.0f;
                    for (int i = 0; i < n; ++i) a += pr[i] * ldc(cache, static_cast<size_t>(j0 + i) * W + k, cache_f32);
                    acc[r] += a;
                }
            }
            b.sync();
        }
        for (int r = 0; r < kMaxAcc; ++r) {
            const int k = tid + r * kAttBlk;
            if (k < kv_lora) ctx[static_cast<size_t>(th) * kv_lora + k] = acc[r] / l;
        }
    });
}

// out[t][h][v] = (sum_k ctx[t][h][k] * wv_b[h][v][k]) * sigmoid(gate_logit[t][h]).  grid (N, H, 8), block 128
void mla_out(const float* ctx, const uint16_t* wv_b, const float* gate_logit, float* out, int N, int H, int vhead, int kv_lora, cudaStream_t s) {
    constexpr int GZ = 8;
    sy::launch(s, N * H * GZ, 128, kv_lora * sizeof(float), [=](sy::Blk b, char* smem) {
        float* cs = reinterpret_cast<float*>(smem);
        const int t = b.bid() % N, h = (b.bid() / N) % H, z = b.bid() / (N * H), th = t * H + h;
        const int rows_per = (vhead + GZ - 1) / GZ, v0 = z * rows_per, v1 = sycl::min(vhead, v0 + rows_per);
        for (int k = b.tid(); k < kv_lora; k += b.bdim()) cs[k] = ctx[static_cast<size_t>(th) * kv_lora + k];
        b.sync();
        const int lane = b.lane(), w = b.warp(), nw = b.bdim() >> 5;
        const float g = sigmoidf(gate_logit[th]);
        for (int v = v0 + w; v < v1; v += nw) {
            const uint16_t* row = wv_b + (static_cast<size_t>(h) * vhead + v) * kv_lora;
            float a = 0.0f;
            for (int k = lane; k < kv_lora; k += 32) a += cs[k] * bf16f(row[k]);
            a = sy::warp_sum_xor(b, a);
            if (lane == 0) out[static_cast<size_t>(th) * vhead + v] = a * g;
        }
    });
}

}  // namespace strata::ling32::gpu
