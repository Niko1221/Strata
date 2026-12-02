// src/ling32/sycl/ling32_sy_k_spec.cpp - the device-side steps of the speculative cycle on SYCL: top-K (radix select), accept / sample, first-token sampling, KDA rollback, position advance,
// diagnostics and the MTP drafting helpers.  Port of the kernels of ling32_spec.cu (same arithmetic, same Philox stream, same tie rules).
#include "ling32_sy.hpp"
#include "../ling32_spec.hpp"

#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

inline float philox_u(unsigned long long seed, unsigned long long ctr, unsigned stream) {
    uint32_t c0 = static_cast<uint32_t>(ctr), c1 = static_cast<uint32_t>(ctr >> 32), c2 = stream, c3 = 0x5bd1e995u;
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0, p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0, n1 = static_cast<uint32_t>(p1), n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1, n3 = static_cast<uint32_t>(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);   // [0, 1)
}

// the baseline sampler's distribution over a sorted top-k list: softmax(v / temp), cut at top_p (the crossing token kept), renormalised
inline void trunc_probs(const float* v, int n, float temp, float top_p, float* pn, int& cut) {
    const float mx = v[0];
    float z = 0.0f;
    for (int i = 0; i < n; ++i) { pn[i] = sycl::exp((v[i] - mx) / temp); z += pn[i]; }
    cut = n;
    if (top_p < 1.0f) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) { acc += pn[i] / z; if (acc >= top_p) { cut = i + 1; break; } }
    }
    float zc = 0.0f;
    for (int i = 0; i < cut; ++i) zc += pn[i];
    for (int i = 0; i < cut; ++i) pn[i] /= zc;
    for (int i = cut; i < n; ++i) pn[i] = 0.0f;
}

// block sum in the order of ling32_spec.cu: warp butterfly, then the warp totals added in index order (safe to call repeatedly)
inline float block_sum_seq(const sy::Blk& b, float v, float* sm) {
    const int nw = (b.bdim() + 31) >> 5;
    v = sy::warp_sum_xor(b, v);
    if (b.lane() == 0) sm[b.warp()] = v;
    b.sync();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sm[i];
    b.sync();
    return t;
}

inline uint32_t f2key(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0xFF800000u;   // NaN ranks last
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

using LocalU32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::generic_space>;   // the work-group memory comes in as a plain pointer: generic space, not local_space
using LocalI32 = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::generic_space>;

// the shared body of a draft pick: candidates (sorted desc, ties by lower id) -> token
inline void pick_from_sorted(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, int* ids, int* q_tok, float* q_p, int* q_n) {
    float* qp = q_p + static_cast<size_t>(slot) * 64;
    int* qt = q_tok + static_cast<size_t>(slot) * 64;
    int tok;
    if (cfg->temp <= 0.0f) {
        tok = ci[0];
        qt[0] = tok;
        qp[0] = 1.0f;
        q_n[slot] = 1;
    } else {
        float pn[64];
        const int ke = sycl::min(sycl::max(cfg->top_k, 1), 64);
        int cut;
        trunc_probs(cv, ke, cfg->temp, cfg->top_p, pn, cut);
        const float u = philox_u(cfg->seed, st->ctr, 200u + slot);
        float acc = 0.0f;
        int pick = cut - 1;
        for (int i = 0; i < cut; ++i) { acc += pn[i]; if (u < acc) { pick = i; break; } }
        tok = ci[pick];
        for (int i = 0; i < cut; ++i) { qt[i] = ci[i]; qp[i] = pn[i]; }
        q_n[slot] = cut;
    }
    ids[slot + 1] = tok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------- top-K (radix select, exact, ties by lower index); K <= 64
void topk_rows(const float* x, int rows, int V, long stride, int K, float* ov, int* oi, cudaStream_t s) {
    constexpr int kThreads = 1024;
    const size_t smem = (256 + 3 + 64 + 64 + kThreads) * 4;
    sy::launch(s, rows, kThreads, smem, [=](sy::Blk b, char* smemp) {
        const float* row = x + static_cast<size_t>(b.bid()) * stride;
        uint32_t* hist = reinterpret_cast<uint32_t*>(smemp);
        uint32_t* s_prefix = hist + 256;
        int* s_rem = reinterpret_cast<int*>(s_prefix + 1);
        int* s_cnt = s_rem + 1;
        float* sv = reinterpret_cast<float*>(s_cnt + 1);
        int* si = reinterpret_cast<int*>(sv + 64);
        int* tie_scan = si + 64;
        const int tid = b.tid();
        uint32_t prefix = 0;
        int rem = K;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int i = tid; i < 256; i += kThreads) hist[i] = 0;
            b.sync();
            for (int i = tid; i < V; i += kThreads) {
                const uint32_t k = f2key(row[i]);
                if (pass == 0 || (k >> (shift + 8)) == prefix) LocalU32(hist[(k >> shift) & 255u]).fetch_add(1u);
            }
            b.sync();
            if (tid == 0) {
                int cum = 0, bb = 255;
                for (; bb > 0; --bb) {
                    if (cum + static_cast<int>(hist[bb]) >= rem) break;
                    cum += static_cast<int>(hist[bb]);
                }
                *s_prefix = (prefix << 8) | static_cast<uint32_t>(bb);
                *s_rem = rem - cum;
            }
            b.sync();
            prefix = *s_prefix;
            rem = *s_rem;
        }
        const uint32_t kth = prefix;
        if (tid == 0) *s_cnt = 0;
        b.sync();
        for (int i = tid; i < V; i += kThreads) {
            if (f2key(row[i]) > kth) {
                const int p = LocalI32(*s_cnt).fetch_add(1);
                if (p < 64) { sv[p] = row[i]; si[p] = i; }
            }
        }
        const int chunk = (V + kThreads - 1) / kThreads, lo = sycl::min(V, tid * chunk), hi = sycl::min(V, lo + chunk);
        int cnt = 0;
        for (int i = lo; i < hi; ++i) cnt += (f2key(row[i]) == kth);
        tie_scan[tid] = cnt;
        b.sync();
        if (tid == 0) {
            int sum = 0;
            for (int t = 0; t < kThreads; ++t) { const int c = tie_scan[t]; tie_scan[t] = sum; sum += c; }
        }
        b.sync();
        const int before = tie_scan[tid];
        if (before < rem) {
            int take = sycl::min(cnt, rem - before);
            for (int i = lo; i < hi && take > 0; ++i)
                if (f2key(row[i]) == kth) {
                    const int p = LocalI32(*s_cnt).fetch_add(1);
                    if (p < 64) { sv[p] = row[i]; si[p] = i; }
                    --take;
                }
        }
        b.sync();
        if (tid < K) {
            const float v = sv[tid];
            const int ix = si[tid];
            int rank = 0;
            for (int j = 0; j < K; ++j) rank += (sv[j] > v || (sv[j] == v && si[j] < ix)) ? 1 : 0;
            ov[static_cast<size_t>(b.bid()) * K + rank] = v;
            oi[static_cast<size_t>(b.bid()) * K + rank] = ix;
        }
    });
}

// ---------------------------------------------------------------------------------------------- accept / first token
void spec_accept(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int N, int* ids, const int* q_tok, const float* q_p, const int* q_n, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) {
        if (b.tid() != 0) return;
        const int D = N - 1;
        int a = 0, bonus;
        if (cfg->temp <= 0.0f) {
            while (a < D && ids[a + 1] == ti[static_cast<size_t>(a) * K]) ++a;
            bonus = ti[static_cast<size_t>(a) * K];
        } else {
            float pn[64], r[64];
            int cut = 0;
            bool rejected = false;
            bonus = -1;
            for (int i = 1; i <= D; ++i) {
                trunc_probs(tv + static_cast<size_t>(i - 1) * K, K, cfg->temp, cfg->top_p, pn, cut);
                const int t = ids[i];
                float p_t = 0.0f, q_t = 0.0f;
                for (int j = 0; j < cut; ++j) if (ti[static_cast<size_t>(i - 1) * K + j] == t) p_t = pn[j];
                for (int j = 0; j < q_n[i - 1]; ++j) if (q_tok[static_cast<size_t>(i - 1) * 64 + j] == t) q_t = q_p[static_cast<size_t>(i - 1) * 64 + j];
                const float u = philox_u(cfg->seed, st->ctr, static_cast<unsigned>((i - 1) * 4));
                if (q_t > 0.0f && u * q_t < p_t) { a = i; continue; }
                float sum = 0.0f;
                for (int j = 0; j < cut; ++j) {
                    float qq = 0.0f;
                    const int tj = ti[static_cast<size_t>(i - 1) * K + j];
                    for (int l = 0; l < q_n[i - 1]; ++l) if (q_tok[static_cast<size_t>(i - 1) * 64 + l] == tj) qq = q_p[static_cast<size_t>(i - 1) * 64 + l];
                    r[j] = sycl::fmax(0.0f, pn[j] - qq);
                    sum += r[j];
                }
                if (!(sum > 0.0f)) { for (int j = 0; j < cut; ++j) r[j] = pn[j]; sum = 1.0f; }
                const float u2 = philox_u(cfg->seed, st->ctr, static_cast<unsigned>((i - 1) * 4 + 1)) * sum;
                float acc = 0.0f;
                int pick = cut - 1;
                for (int j = 0; j < cut; ++j) { acc += r[j]; if (u2 < acc) { pick = j; break; } }
                bonus = ti[static_cast<size_t>(i - 1) * K + pick];
                rejected = true;
                break;
            }
            if (!rejected) {
                trunc_probs(tv + static_cast<size_t>(D) * K, K, cfg->temp, cfg->top_p, pn, cut);
                const float u = philox_u(cfg->seed, st->ctr, static_cast<unsigned>(D * 4 + 2));
                float acc = 0.0f;
                int pick = cut - 1;
                for (int j = 0; j < cut; ++j) { acc += pn[j]; if (u < acc) { pick = j; break; } }
                bonus = ti[static_cast<size_t>(D) * K + pick];
            }
        }
        st->out[0] = a;
        for (int i = 1; i <= a; ++i) st->out[i] = ids[i];
        st->out[a + 1] = bonus;
        st->out[11] = 0;
        st->out[12] = N;
        ids[0] = bonus;
        st->nacc = a + 1;
        st->hrow = a;
        st->grow = a;
        st->ctr += 1;
    });
}

void spec_first(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int* ids, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) {
        if (b.tid() != 0) return;
        int tok;
        if (cfg->temp <= 0.0f) {
            tok = ti[0];
        } else {
            float pn[64];
            int cut;
            trunc_probs(tv, K, cfg->temp, cfg->top_p, pn, cut);
            const float u = philox_u(cfg->seed, st->ctr, 999u);
            float acc = 0.0f;
            int pick = cut - 1;
            for (int j = 0; j < cut; ++j) { acc += pn[j]; if (u < acc) { pick = j; break; } }
            tok = ti[pick];
        }
        st->out[0] = 0;
        st->out[1] = tok;
        st->out[11] = 1;
        st->out[12] = 1;
        ids[0] = tok;
        st->ctr += 1;
    });
}

// ---------------------------------------------------------------------------------------------- rollback, position, diagnostics
void kda_rollback(float* S_pool, const float* snap, float* hist_pool, const float* hist_ext, int n_kda, size_t S_sz, int C, int N, int slots, int ext_len, const SpecDevState* st, cudaStream_t s) {
    sy::launch(s, 512, 256, 0, [=](sy::Blk b, char*) {
        const int a = st->nacc - 1;
        if (a >= N - 1) return;   // everything accepted: the live state is the one after the last token
        const size_t tid = static_cast<size_t>(b.bid()) * b.bdim() + b.tid(), nth = static_cast<size_t>(b.nblk()) * b.bdim();
        for (size_t i = tid; i < static_cast<size_t>(n_kda) * S_sz; i += nth) {
            const size_t k = i / S_sz, o = i - k * S_sz;
            S_pool[i] = snap[(k * slots + a) * S_sz + o];
        }
        const size_t hsz = static_cast<size_t>(3) * C * 3;   // [which][c][3]
        for (size_t i = tid; i < static_cast<size_t>(n_kda) * 3 * C; i += nth) {
            const size_t k = i / (3 * C), wc = i - k * 3 * C;   // wc = which * C + c
            const float* ex = hist_ext + (k * 3 * C + wc) * ext_len;
            float* hp = hist_pool + k * hsz + wc * 3;
            const int n = st->nacc;
            hp[0] = ex[n];
            hp[1] = ex[n + 1];
            hp[2] = ex[n + 2];
        }
    });
}

void pos_advance(int* d_pos, const SpecDevState* st, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) { if (b.tid() == 0) *d_pos += st->nacc; });
}

void count_unique(const int* ridx, int P, int n_exp, int* out, cudaStream_t s) {
    sy::launch(s, 1, 256, 32 * 4, [=](sy::Blk b, char* smem) {
        uint32_t* bits = reinterpret_cast<uint32_t*>(smem);
        if (b.tid() < 32) bits[b.tid()] = 0u;
        b.sync();
        for (int i = b.tid(); i < P; i += b.bdim()) { const int e = ridx[i]; if (e >= 0 && e < n_exp) LocalU32(bits[e >> 5]).fetch_or(1u << (e & 31)); }
        b.sync();
        if (b.tid() == 0) {
            int n = 0;
            for (int w = 0; w < (n_exp + 31) / 32; ++w) n += static_cast<int>(sycl::popcount(bits[w]));
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device> g(*out);
            g.fetch_add(n);
        }
    });
}

void spec_unit_probs(const float* vals, int n, float temp, float top_p, float* pn, int* cut, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) { if (b.tid() == 0) { int c; trunc_probs(vals, n, temp, top_p, pn, c); *cut = c; } });
}

// ---------------------------------------------------------------------------------------------- MTP drafting helpers
void mtp_cat(const float* E, const float* X, const float* wfin, const float* wen, const float* whn, float eps, float* cat, int N, int D, cudaStream_t s) {
    sy::launch(s, N, 256, 32 * 4, [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        const int r = b.bid();
        const float* e = E + static_cast<size_t>(r) * D;
        const float* x = X + static_cast<size_t>(r) * D;
        float* o = cat + static_cast<size_t>(r) * 2 * D;
        float sacc = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) sacc += e[d] * e[d];
        const float ie = sycl::rsqrt(block_sum_seq(b, sacc, sm) / D + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) o[d] = e[d] * ie * wen[d];
        float it = 1.0f;
        if (wfin) {
            sacc = 0.0f;
            for (int d = b.tid(); d < D; d += b.bdim()) sacc += x[d] * x[d];
            it = sycl::rsqrt(block_sum_seq(b, sacc, sm) / D + eps);
        }
        sacc = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) { const float t = wfin ? x[d] * it * wfin[d] : x[d]; sacc += t * t; }
        const float i2 = sycl::rsqrt(block_sum_seq(b, sacc, sm) / D + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) { const float t = wfin ? x[d] * it * wfin[d] : x[d]; o[D + d] = t * i2 * whn[d]; }
    });
}

void mtp_nxt(const SpecDevState* st, const int* ids, int N, int* nxt, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) {
        const int a = st->out[0];
        for (int i = b.tid(); i < N; i += b.bdim()) nxt[i] = i <= a ? st->out[1 + i] : ids[sycl::min(i + 1, N - 1)];
    });
}

void mtp_pos(const int* d_pos, int off, int* dst, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) { if (b.tid() == 0) *dst = *d_pos + off; });
}

void mtp_gather(const float* src, const SpecDevState* st, int row_fixed, int D, float* dst, cudaStream_t s) {
    sy::launch(s, 1, 256, 0, [=](sy::Blk b, char*) {
        const int row = row_fixed >= 0 ? row_fixed : st->out[0];
        for (int d = b.tid(); d < D; d += b.bdim()) dst[d] = src[static_cast<size_t>(row) * D + d];
    });
}

void mtp_setk(SpecDevState* st, int K, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) { if (b.tid() == 0) { st->dnext = K; st->out[10] = K; } });
}

void mtp_pick(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) {
    sy::launch(s, 1, 32, 0, [=](sy::Blk b, char*) { if (b.tid() == 0) pick_from_sorted(cfg, st, slot, cv, ci, ids, q_tok, q_p, q_n); });
}

// the same pick when the candidates come from a low-bit copy of the head: their logits are recomputed with the exact S8_K head rows against hout, then sorted and drawn.  One block of 256 threads.
void mtp_pick_rr(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, const uint8_t* head, int D, const float* hout, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) {
    sy::launch(s, 1, 256, (64 * 3) * 4 + (64 * 2) * 4, [=](sy::Blk b, char* smem) {
        float* sl = reinterpret_cast<float*>(smem);
        float* ss = sl + 64;
        int* sg = reinterpret_cast<int*>(ss + 64);
        int* sgs = sg + 64;
        const int tid = b.tid(), lane = b.lane(), w = b.warp();
        if (tid < 64) { sg[tid] = ci[tid]; sl[tid] = cv[tid]; }
        b.sync();
        const int nsb = D / 256;
        for (int c = w; c < 64; c += 8) {
            const uint8_t* rowp = head + static_cast<size_t>(sg[c]) * nsb * sy::Sk<8>::kBytes;
            float acc[1] = {0.0f};
            sy::row_dot<8, 1, false>(rowp, nsb, hout, D, 1, 0, lane, acc);
            const float sc = sy::warp_sum_xor(b, acc[0]);
            if (lane == 0) sl[c] = sc;
        }
        b.sync();
        if (tid < 64) {
            const float v = sl[tid];
            const int g = sg[tid];
            int rank = 0;
            for (int j = 0; j < 64; ++j) rank += (sl[j] > v || (sl[j] == v && sg[j] < g)) ? 1 : 0;
            ss[rank] = v;
            sgs[rank] = g;
        }
        b.sync();
        if (tid == 0) pick_from_sorted(cfg, st, slot, ss, sgs, ids, q_tok, q_p, q_n);
    });
}

}  // namespace strata::ling32::gpu
