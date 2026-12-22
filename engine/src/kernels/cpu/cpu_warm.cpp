#include "strata/kernels/cpu/cpu_warm.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu {

namespace {

inline void quantize_router_block(const float v[32], uint8_t out[16], float& scale) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 7.0f;
    scale = d;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const long c0 = d > 0.0f ? std::lrintf(v[i] * id) : 0L;
        const long c1 = d > 0.0f ? std::lrintf(v[i + 16] * id) : 0L;
        const int q0 = (int) std::clamp<long>(c0, -7L, 7L) + 8;
        const int q1 = (int) std::clamp<long>(c1, -7L, 7L) + 8;
        out[i] = (uint8_t) (q0 | (q1 << 4));
    }
}

void quantize_x_scalar(const float* x_f, int n_tok, int n_embd, int8_t* xq, float* xs) {
    const int NB = n_embd / 32;
    for (int t = 0; t < n_tok; ++t) {
        for (int b = 0; b < NB; ++b) {
            const float* src = x_f + ((size_t) t * NB + b) * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.0f;
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            xs[(size_t) t * NB + b] = d;
            int8_t* dst = xq + ((size_t) t * NB + b) * 32;
            for (int i = 0; i < 32; ++i) {
                const long q = amax > 0.0f ? std::lrintf(src[i] * id) : 0L;
                dst[i] = (int8_t) std::clamp<long>(q, -127L, 127L);
            }
        }
    }
}

#if defined(__AVX2__)
void quantize_x_avx2(const float* x_f, int n_tok, int n_embd, int8_t* xq, float* xs) {
    const int NB = n_embd / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int b = 0; b < NB; ++b) {
            const float* src = x_f + ((size_t) t * NB + b) * 32;
            const __m256 v0 = _mm256_loadu_ps(src + 0);
            const __m256 v1 = _mm256_loadu_ps(src + 8);
            const __m256 v2 = _mm256_loadu_ps(src + 16);
            const __m256 v3 = _mm256_loadu_ps(src + 24);
            __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
            __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
            __m256 m = _mm256_max_ps(m01, m23);
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float amax = _mm_cvtss_f32(m128);
            const float d = amax / 127.0f;
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            xs[(size_t) t * NB + b] = d;
            int8_t* dst = xq + ((size_t) t * NB + b) * 32;
            if (amax == 0.0f) {
                _mm256_storeu_si256((__m256i*) dst, _mm256_setzero_si256());
                continue;
            }
            const __m256 vid = _mm256_set1_ps(id);
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
            const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            const __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256((__m256i*) dst, q);
        }
    }
}

void warm_logits_avx2(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32;
    const int pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * (size_t) c.n_expert * (size_t) (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * (size_t) c.n_expert * (size_t) NB;
    const int8_t* XQ = c.xq.data();
    const float* XS = c.xs.data();
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i off = _mm_set1_epi8(8);
    constexpr int kTile = 8;
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* row = R + (size_t) e * (size_t) (c.n_embd / 2);
        const float* srow = S + (size_t) e * (size_t) NB;
        for (int t0 = 0; t0 < pt; t0 += kTile) {
            const int nt = std::min(kTile, pt - t0);
            __m256 acc[kTile];
            for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < NB; ++b) {
                const __m128i q = _mm_loadu_si128((const __m128i*) (row + (size_t) b * 16));
                const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off);
                const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off);
                const __m256i wl = _mm256_cvtepi8_epi16(ql);
                const __m256i wh = _mm256_cvtepi8_epi16(qh);
                const float sw = srow[b];
                for (int t = 0; t < nt; ++t) {
                    const size_t xblk = (size_t) (t0 + t) * (size_t) NB + (size_t) b;
                    const __m256i x = _mm256_loadu_si256((const __m256i*) (XQ + xblk * 32));
                    const __m256i p = _mm256_add_epi32(
                        _mm256_madd_epi16(wl, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x))),
                        _mm256_madd_epi16(wh, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1))));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sw * XS[xblk]), acc[t]);
                }
            }
            for (int t = 0; t < nt; ++t) {
                __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                v = _mm_add_ps(v, _mm_movehl_ps(v, v));
                v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
                c.logits[(size_t) (t0 + t) * (size_t) c.n_expert + (size_t) e] = _mm_cvtss_f32(v);
            }
        }
    }
}
#endif

void warm_logits_scalar(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32;
    const int pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * (size_t) c.n_expert * (size_t) (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * (size_t) c.n_expert * (size_t) NB;
    const int8_t* XQ = c.xq.data();
    const float* XS = c.xs.data();
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* row = R + (size_t) e * (size_t) (c.n_embd / 2);
        const float* srow = S + (size_t) e * (size_t) NB;
        for (int t = 0; t < pt; ++t) {
            float acc = 0.0f;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* rb = row + (size_t) b * 16;
                const size_t xblk = (size_t) t * (size_t) NB + (size_t) b;
                const int8_t* xb = XQ + xblk * 32;
                int32_t dot = 0;
                for (int i = 0; i < 16; ++i) {
                    const int w0 = (int) (rb[i] & 0x0fu) - 8;
                    const int w1 = (int) (rb[i] >> 4) - 8;
                    dot += w0 * (int) xb[i] + w1 * (int) xb[i + 16];
                }
                acc += (float) dot * (srow[b] * XS[xblk]);
            }
            c.logits[(size_t) t * (size_t) c.n_expert + (size_t) e] = acc;
        }
    }
}

void warm_select(CpuWarm& c) {
    const int NE = c.n_expert;
    const int K = std::min(c.k, 16);
    float score[CpuWarm::kMaxExperts] = {};
    for (int t = 0; t < c.n_tok; ++t) {
        const float* lg = c.logits.data() + (size_t) t * (size_t) NE;
        int top[16];
        float val[16];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) {
                val[j] = val[j - 1];
                top[j] = top[j - 1];
                --j;
            }
            val[j] = v;
            top[j] = e;
        }
        float w[16], sum = 0.0f;
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            if (c.res[(size_t) e] >= 0) continue;   // GPU-resident expert
            score[e] += w[j] * inv;
        }
    }
    int np = 0;
    const int want = std::clamp(c.top_n, 1, CpuWarm::kMaxTop);
    for (int p = 0; p < want; ++p) {
        int best = -1;
        for (int e = 0; e < NE; ++e) {
            if (score[e] > 0.0f && (best < 0 || score[e] > score[best])) best = e;
        }
        if (best < 0) break;
        score[best] = 0.0f;
        const uint8_t* b = c.blob_fn(c.blob_ctx, c.layer, best);
        if (b != nullptr) c.blobs[np++] = b;
    }
    c.n_picks = np;
}

// 2*W jobs: jobs 0..W-1 score router slices, last finisher runs warm_select;
// jobs W..2W-1 stream gate/up then down weights of the picked expert(s) into L3.
void warm_job(void* ctx, int j, int W, const std::atomic<bool>& stop) {
    CpuWarm& c = *(CpuWarm*) ctx;
    if (j < W) {
        const int e0 = c.n_expert * j / W;
        const int e1 = c.n_expert * (j + 1) / W;
#if defined(__AVX2__)
        if (cpu_avx2_ok()) warm_logits_avx2(c, e0, e1, stop);
        else warm_logits_scalar(c, e0, e1, stop);
#else
        warm_logits_scalar(c, e0, e1, stop);
#endif
        if (c.arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            if (!stop.load(std::memory_order_relaxed)) warm_select(c);
            c.ready.store(1, std::memory_order_release);
        }
        return;
    }
    const int w = j - W;
    while (c.ready.load(std::memory_order_acquire) == 0) {
        if (stop.load(std::memory_order_relaxed)) return;
        strata_cpu_pause();
    }
    if (c.n_picks <= 0) return;
    uint64_t x = 0;
    for (int p = 0; p < c.n_picks; ++p) {
        const uint8_t* blob = c.blobs[p];
        if (blob == nullptr) continue;
        // Gate/up first (computed first in the next layer), then down.
        for (int part = 0; part < 2; ++part) {
            const size_t r0 = part == 0 ? 0 : c.down_off;
            const size_t r1 = part == 0 ? c.down_off : c.bytes;
            if (r1 <= r0) continue;
            const size_t per = ((r1 - r0 + (size_t) W - 1) / (size_t) W + 63u) & ~(size_t) 63u;
            const size_t b0 = std::min(r1, r0 + per * (size_t) w);
            const size_t b1 = std::min(r1, b0 + per);
            for (size_t o = b0; o < b1; o += 4096) {
                if (stop.load(std::memory_order_relaxed)) {
                    part = 2;
                    p = c.n_picks;
                    break;
                }
                const uint8_t* ptr = blob + o;
                const size_t n = std::min<size_t>(4096, b1 - o);
                for (size_t q = 0; q + 8 <= n; q += 64) x += *(const volatile uint64_t*) (ptr + q);
            }
        }
    }
    if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);
}

}  // namespace

bool CpuWarm::init_bf16(int n_layers_, int n_expert_, int n_embd_, const uint16_t* const* layers,
                        ExpertPool* pool_, BlobFn fn, void* ctx, int top_n_) {
    stop();
    if (n_layers_ <= 0 || n_expert_ <= 0 || n_expert_ > kMaxExperts || n_embd_ <= 0 || (n_embd_ % 32) != 0 ||
        layers == nullptr || pool_ == nullptr || fn == nullptr) {
        return false;
    }
    const int NB = n_embd_ / 32;
    rq.assign((size_t) n_layers_ * (size_t) n_expert_ * (size_t) (n_embd_ / 2), 0);
    rs.assign((size_t) n_layers_ * (size_t) n_expert_ * (size_t) NB, 0.0f);
    for (int l = 0; l < n_layers_; ++l) {
        const uint16_t* src = layers[l];
        if (src == nullptr) { rq.clear(); rs.clear(); return false; }
        for (int e = 0; e < n_expert_; ++e) {
            for (int b = 0; b < NB; ++b) {
                float v[32];
                const uint16_t* sb = src + ((size_t) e * (size_t) n_embd_ + (size_t) b * 32);
                for (int i = 0; i < 32; ++i) {
                    const uint32_t u = (uint32_t) sb[i] << 16;
                    std::memcpy(&v[i], &u, 4);
                }
                const size_t blk = ((size_t) l * (size_t) n_expert_ + (size_t) e) * (size_t) NB + (size_t) b;
                quantize_router_block(v, rq.data() + blk * 16, rs[blk]);
            }
        }
    }
    n_layers = n_layers_;
    n_expert = n_expert_;
    n_embd = n_embd_;
    pool = pool_;
    blob_fn = fn;
    blob_ctx = ctx;
    top_n = std::clamp(top_n_, 1, kMaxTop);
    res.resize((size_t) n_expert_);
    return true;
}

bool CpuWarm::init_f32(int n_layers_, int n_expert_, int n_embd_, const float* const* layers,
                       ExpertPool* pool_, BlobFn fn, void* ctx, int top_n_) {
    stop();
    if (n_layers_ <= 0 || n_expert_ <= 0 || n_expert_ > kMaxExperts || n_embd_ <= 0 || (n_embd_ % 32) != 0 ||
        layers == nullptr || pool_ == nullptr || fn == nullptr) {
        return false;
    }
    const int NB = n_embd_ / 32;
    rq.assign((size_t) n_layers_ * (size_t) n_expert_ * (size_t) (n_embd_ / 2), 0);
    rs.assign((size_t) n_layers_ * (size_t) n_expert_ * (size_t) NB, 0.0f);
    for (int l = 0; l < n_layers_; ++l) {
        const float* src = layers[l];
        if (src == nullptr) { rq.clear(); rs.clear(); return false; }
        for (int e = 0; e < n_expert_; ++e) {
            for (int b = 0; b < NB; ++b) {
                const float* sb = src + ((size_t) e * (size_t) n_embd_ + (size_t) b * 32);
                const size_t blk = ((size_t) l * (size_t) n_expert_ + (size_t) e) * (size_t) NB + (size_t) b;
                quantize_router_block(sb, rq.data() + blk * 16, rs[blk]);
            }
        }
    }
    n_layers = n_layers_;
    n_expert = n_expert_;
    n_embd = n_embd_;
    pool = pool_;
    blob_fn = fn;
    blob_ctx = ctx;
    top_n = std::clamp(top_n_, 1, kMaxTop);
    res.resize((size_t) n_expert_);
    return true;
}

void CpuWarm::trigger(int next_layer, const float* x_f, int n_tok_, int k_,
                      const int32_t* res_row, size_t down_off_, size_t bytes_) {
    if (!enabled() || next_layer < 0 || next_layer >= n_layers || x_f == nullptr || n_tok_ <= 0 ||
        k_ <= 0 || res_row == nullptr || bytes_ == 0 || pool->workers() <= 1) {
        return;
    }
    pool->idle_stop();
    layer = next_layer;
    n_tok = n_tok_;
    k = k_;
    down_off = std::min(down_off_, bytes_);
    bytes = bytes_;
    const int NB = n_embd / 32;
    const size_t need_xq = (size_t) n_tok * (size_t) n_embd;
    const size_t need_xs = (size_t) n_tok * (size_t) NB;
    const size_t need_lg = (size_t) n_tok * (size_t) n_expert;
    if (xq.size() < need_xq) xq.resize(need_xq);
    if (xs.size() < need_xs) xs.resize(need_xs);
    if (logits.size() < need_lg) logits.resize(need_lg);
    std::memcpy(res.data(), res_row, (size_t) n_expert * sizeof(int32_t));
#if defined(__AVX2__)
    if (cpu_avx2_ok()) quantize_x_avx2(x_f, n_tok, n_embd, xq.data(), xs.data());
    else quantize_x_scalar(x_f, n_tok, n_embd, xq.data(), xs.data());
#else
    quantize_x_scalar(x_f, n_tok, n_embd, xq.data(), xs.data());
#endif
    arrive.store(0, std::memory_order_relaxed);
    ready.store(0, std::memory_order_relaxed);
    n_picks = 0;
    pool->idle_start(&warm_job, this, 2 * pool->workers());
}

}  // namespace strata::kernels::cpu
