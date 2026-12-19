#include "q4_sgf.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::q4lite {

namespace {

namespace K = strata::kernels;

constexpr float kRmsEps = 1e-6f;
constexpr int kMaxSubSlice = 256;
constexpr int kSgfDecodeSplits = 8;

inline size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

__global__ void __launch_bounds__(256)
k_sgf_rmsnorm(const float* __restrict__ x, int in_stride, const float* __restrict__ gamma,
              float* __restrict__ out, int rows, int hd) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (r >= rows || d >= hd) return;
    const float v = x[(size_t)r * in_stride + d];
    float sq = v * v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    __shared__ float warp_sq[8];
    if ((d & 31) == 0) warp_sq[d >> 5] = sq;
    __syncthreads();
    float tot = (d < 8) ? warp_sq[d] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (d == 0) warp_sq[0] = rsqrtf(tot / (float)hd + kRmsEps);
    __syncthreads();
    out[(size_t)r * hd + d] = v * warp_sq[0] * gamma[d];
}

__global__ void __launch_bounds__(256)
k_sgf_append_linear(uint16_t* __restrict__ dst_k, uint16_t* __restrict__ dst_v, float* __restrict__ dst_pos,
                    const float* __restrict__ src_k, const float* __restrict__ src_v,
                    int nkv, int cap, int hd, int dst_start, int cnt, float pos0) {
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (idx >= cnt || h >= nkv || d >= hd) return;
    const int slot = dst_start + idx;
    const size_t dst_row = ((size_t)h * cap + slot) * hd + d;
    const size_t src_row = ((size_t)idx * nkv + h) * hd + d;
    dst_k[dst_row] = K::f16_from_f32(src_k[src_row]);
    dst_v[dst_row] = K::f16_from_f32(src_v[src_row]);
    if (d == 0) dst_pos[(size_t)h * cap + slot] = pos0 + (float)idx;
}

__global__ void __launch_bounds__(256)
k_sgf_ring_evict_to_bridge(const uint16_t* __restrict__ win_k, const uint16_t* __restrict__ win_v,
                           const float* __restrict__ win_pos, const uint8_t* __restrict__ win_sink,
                           uint16_t* __restrict__ br_k, uint16_t* __restrict__ br_v,
                           float* __restrict__ br_pos, uint8_t* __restrict__ br_sink,
                           int win_cap, int br_cap, int hd, int win_head, int br_start, int overflow) {
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (idx >= overflow || d >= hd) return;
    const int w_slot = (win_head + idx) % win_cap;
    const int b_slot = br_start + idx;
    const size_t w_off = ((size_t)h * win_cap + w_slot) * hd + d;
    const size_t b_off = ((size_t)h * br_cap + b_slot) * hd + d;
    br_k[b_off] = win_k[w_off];
    br_v[b_off] = win_v[w_off];
    if (d == 0) {
        br_pos[(size_t)h * br_cap + b_slot] = win_pos[(size_t)h * win_cap + w_slot];
        if (h == 0 && br_sink && win_sink) br_sink[b_slot] = win_sink[w_slot];
    }
}

__global__ void __launch_bounds__(256)
k_sgf_ring_append_win(uint16_t* __restrict__ win_k, uint16_t* __restrict__ win_v,
                      float* __restrict__ win_pos, uint8_t* __restrict__ win_sink,
                      const float* __restrict__ src_k, const float* __restrict__ src_v,
                      const uint8_t* __restrict__ src_sink,
                      int nkv, int win_cap, int hd, int win_head, int cur_n_win, int cnt, float pos0) {
    const int idx = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (idx >= cnt || h >= nkv || d >= hd) return;
    const int slot = (win_head + cur_n_win + idx) % win_cap;
    const size_t dst_row = ((size_t)h * win_cap + slot) * hd + d;
    const size_t src_row = ((size_t)idx * nkv + h) * hd + d;
    win_k[dst_row] = K::f16_from_f32(src_k[src_row]);
    win_v[dst_row] = K::f16_from_f32(src_v[src_row]);
    if (d == 0) {
        win_pos[(size_t)h * win_cap + slot] = pos0 + (float)idx;
        if (win_sink && h == 0) win_sink[slot] = src_sink ? src_sink[idx] : 0;
    }
}

__global__ void __launch_bounds__(256)
k_sgf_absorb_bridge_async(uint16_t* __restrict__ gist_k, uint16_t* __restrict__ gist_v,
                          float* __restrict__ gist_mass, float* __restrict__ gist_pos, float* __restrict__ gist_read,
                          const uint16_t* __restrict__ br_k, const uint16_t* __restrict__ br_v,
                          const float* __restrict__ br_pos, const uint8_t* __restrict__ br_sink,
                          int gist_buf_cap, int br_cap, int hd, int n_bridge, bool filter_sinks,
                          int32_t* __restrict__ d_gist_cnt, int64_t* __restrict__ d_counters) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int cur_gist = d_gist_cnt[h];
    int dst = cur_gist;
    for (int i = 0; i < n_bridge; ++i) {
        if (filter_sinks && br_sink[i] != 0) continue;
        if (dst >= gist_buf_cap) break;
        if (d < hd) {
            gist_k[((size_t)h * gist_buf_cap + dst) * hd + d] = br_k[((size_t)h * br_cap + i) * hd + d];
            gist_v[((size_t)h * gist_buf_cap + dst) * hd + d] = br_v[((size_t)h * br_cap + i) * hd + d];
            if (d == 0) {
                gist_mass[(size_t)h * gist_buf_cap + dst] = 1.0f;
                gist_pos[(size_t)h * gist_buf_cap + dst] = br_pos[(size_t)h * br_cap + i];
                gist_read[(size_t)h * gist_buf_cap + dst] = 0.0f;
            }
        }
        ++dst;
    }
    if (d == 0) {
        d_gist_cnt[h] = dst;
        if (h == 0 && d_counters) {
            d_counters[1] += (int64_t)(n_bridge - (dst - cur_gist));
        }
    }
}

__global__ void __launch_bounds__(128)
k_sgf_row_top4_warp(const uint16_t* __restrict__ gist_k, const float* __restrict__ gist_mass,
                    const float* __restrict__ gist_read, const int32_t* __restrict__ d_gist_cnt,
                    float* __restrict__ top4_buf, int gist_buf_cap, int gist_target,
                    float lambda_mass, float lambda_read) {
    const int h = blockIdx.y;
    const int ng = d_gist_cnt[h];
    if (ng <= gist_target) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + warp;
    if (i >= ng) return;

    const uint16_t* row_ki = gist_k + ((size_t)h * gist_buf_cap + i) * 256;
    float ki[8];
    float sq_i = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ki[k] = K::f32_from_f16(row_ki[lane + 32 * k]);
        sq_i += ki[k] * ki[k];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq_i += __shfl_xor_sync(0xffffffffu, sq_i, o);
    const float inv_ni = rsqrtf(sq_i + 1e-8f);
    const float mi = gist_mass[(size_t)h * gist_buf_cap + i];
    const float ri = gist_read[(size_t)h * gist_buf_cap + i];

    float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
    int bj0 = -1, bj1 = -1, bj2 = -1, bj3 = -1;

    for (int j = 0; j < ng; ++j) {
        if (j == i) continue;
        const uint16_t* row_kj = gist_k + ((size_t)h * gist_buf_cap + j) * 256;
        float dot = 0.0f, sq_j = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float kj = K::f32_from_f16(row_kj[lane + 32 * k]);
            dot  += ki[k] * kj;
            sq_j += kj * kj;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot  += __shfl_xor_sync(0xffffffffu, dot, o);
            sq_j += __shfl_xor_sync(0xffffffffu, sq_j, o);
        }
        if (lane == 0) {
            const float cos_sim = dot * inv_ni * rsqrtf(sq_j + 1e-8f);
            const float dist = 1.0f - fmaxf(-1.0f, fminf(1.0f, cos_sim));
            const float mj = gist_mass[(size_t)h * gist_buf_cap + j];
            const float rj = gist_read[(size_t)h * gist_buf_cap + j];
            const float topic_pen = (cos_sim < 0.20f) ? 0.35f : 0.0f;
            const float c = dist + lambda_mass * __log2f(1.0f + mi + mj) + lambda_read * (ri + rj) + topic_pen;
            if (c < bc0) {
                bc3 = bc2; bj3 = bj2;
                bc2 = bc1; bj2 = bj1;
                bc1 = bc0; bj1 = bj0;
                bc0 = c;   bj0 = j;
            } else if (c < bc1) {
                bc3 = bc2; bj3 = bj2;
                bc2 = bc1; bj2 = bj1;
                bc1 = c;   bj1 = j;
            } else if (c < bc2) {
                bc3 = bc2; bj3 = bj2;
                bc2 = c;   bj2 = j;
            } else if (c < bc3) {
                bc3 = c;   bj3 = j;
            }
        }
    }
    if (lane == 0) {
        float* h_c = top4_buf + (size_t)h * 8 * gist_buf_cap;
        int32_t* h_j = reinterpret_cast<int32_t*>(h_c + 4 * gist_buf_cap);
        h_c[i * 4 + 0] = bc0; h_c[i * 4 + 1] = bc1; h_c[i * 4 + 2] = bc2; h_c[i * 4 + 3] = bc3;
        h_j[i * 4 + 0] = bj0; h_j[i * 4 + 1] = bj1; h_j[i * 4 + 2] = bj2; h_j[i * 4 + 3] = bj3;
    }
}

__global__ void __launch_bounds__(256)
k_sgf_merge_and_compact_async(uint16_t* __restrict__ gist_k, uint16_t* __restrict__ gist_v,
                              float* __restrict__ gist_mass, float* __restrict__ gist_pos, float* __restrict__ gist_read,
                              const float* __restrict__ top4_buf, int gist_buf_cap, int gist_target, int hd,
                              int32_t* __restrict__ d_gist_cnt, int64_t* __restrict__ d_counters, int is_last_pass) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int ng = d_gist_cnt[h];
    const int need = ng - gist_target;
    if (need <= 0) return;

    __shared__ uint8_t alive[1024];
    __shared__ uint8_t locked[1024];
    __shared__ float row_best_c[1024];
    __shared__ int16_t sorted_rows[1024];
    __shared__ int32_t picked_i[256];
    __shared__ int32_t picked_j[256];
    __shared__ int n_picked;

    const float* h_c = top4_buf + (size_t)h * 8 * gist_buf_cap;
    const int32_t* h_j = reinterpret_cast<const int32_t*>(h_c + 4 * gist_buf_cap);

    for (int i = tid; i < ng; i += 256) {
        alive[i] = 1;
        locked[i] = 0;
        row_best_c[i] = h_c[i * 4 + 0];
    }
    if (tid == 0) n_picked = 0;
    __syncthreads();

    for (int i = tid; i < ng; i += 256) {
        const float ci = row_best_c[i];
        int rnk = 0;
        for (int b = 0; b < ng; ++b) {
            const float cb = row_best_c[b];
            if (cb < ci || (cb == ci && b < i)) ++rnk;
        }
        sorted_rows[rnk] = (int16_t)i;
    }
    __syncthreads();

    const int round_lim = (need < 256) ? need : 256;
    if (tid == 0) {
        int np = 0;
        for (int r = 0; r < ng && np < round_lim; ++r) {
            const int i = sorted_rows[r];
            if (locked[i]) continue;
            for (int k = 0; k < 4; ++k) {
                const int j = h_j[i * 4 + k];
                if (j >= 0 && j < ng && !locked[j]) {
                    const int lo = (i < j) ? i : j;
                    const int hi = (i < j) ? j : i;
                    locked[lo] = 1;
                    locked[hi] = 1;
                    picked_i[np] = lo;
                    picked_j[np] = hi;
                    ++np;
                    break;
                }
            }
        }
        if (is_last_pass && np < round_lim) {
            int prev_u = -1;
            for (int r = 0; r < ng && np < round_lim; ++r) {
                const int i = sorted_rows[r];
                if (locked[i]) continue;
                if (prev_u < 0) {
                    prev_u = i;
                } else {
                    const int lo = (prev_u < i) ? prev_u : i;
                    const int hi = (prev_u < i) ? i : prev_u;
                    locked[lo] = 1;
                    locked[hi] = 1;
                    picked_i[np] = lo;
                    picked_j[np] = hi;
                    ++np;
                    prev_u = -1;
                }
            }
        }
        n_picked = np;
    }
    __syncthreads();

    const int np = n_picked;
    for (int p = 0; p < np; ++p) {
        const int i = picked_i[p];
        const int j = picked_j[p];
        const float mi = gist_mass[(size_t)h * gist_buf_cap + i];
        const float mj = gist_mass[(size_t)h * gist_buf_cap + j];
        const float pi = gist_pos[(size_t)h * gist_buf_cap + i];
        const float pj = gist_pos[(size_t)h * gist_buf_cap + j];
        const float ri = gist_read[(size_t)h * gist_buf_cap + i];
        const float rj = gist_read[(size_t)h * gist_buf_cap + j];
        const float m_new = mi + mj;
        const float p_new = (mi * pi + mj * pj) / m_new;

        float wi = mi / m_new;
        float wj = mj / m_new;
        if (mi >= 8.0f * mj && mj <= 2.0f && pj > pi) {
            wj = 0.70f; wi = 0.30f;
        } else if (mj >= 8.0f * mi && mi <= 2.0f && pi > pj) {
            wi = 0.70f; wj = 0.30f;
        }

        if (tid < hd) {
            const size_t off_i = ((size_t)h * gist_buf_cap + i) * hd + tid;
            const size_t off_j = ((size_t)h * gist_buf_cap + j) * hd + tid;
            gist_k[off_i] = K::f16_from_f32(wi * K::f32_from_f16(gist_k[off_i]) + wj * K::f32_from_f16(gist_k[off_j]));
            gist_v[off_i] = K::f16_from_f32(wi * K::f32_from_f16(gist_v[off_i]) + wj * K::f32_from_f16(gist_v[off_j]));
        }
        if (tid == 0) {
            gist_mass[(size_t)h * gist_buf_cap + i] = m_new;
            gist_pos[(size_t)h * gist_buf_cap + i] = p_new;
            gist_read[(size_t)h * gist_buf_cap + i] = fmaxf(ri, rj);
            alive[j] = 0;
        }
    }
    __syncthreads();

    __shared__ int16_t alive_idx[1024];
    __shared__ int16_t order[1024];
    __shared__ int n_alive;
    if (tid == 0) {
        int cnt = 0;
        for (int i = 0; i < ng; ++i) {
            if (alive[i]) alive_idx[cnt++] = (int16_t)i;
        }
        n_alive = cnt;
        d_gist_cnt[h] = cnt;
        if (h == 0 && d_counters) d_counters[0] += (int64_t)(ng - cnt);
    }
    __syncthreads();
    const int cnt = n_alive;
    for (int a = tid; a < cnt; a += 256) {
        row_best_c[a] = gist_pos[(size_t)h * gist_buf_cap + alive_idx[a]];
    }
    __syncthreads();
    for (int a = tid; a < cnt; a += 256) {
        const float pa = row_best_c[a];
        int rnk = 0;
        for (int b = 0; b < cnt; ++b) {
            const float pb = row_best_c[b];
            if (pb < pa || (pb == pa && b < a)) ++rnk;
        }
        order[rnk] = alive_idx[a];
    }
    __syncthreads();
    __shared__ uint32_t s_kv_tile[4][1024];
    for (int d0 = 0; d0 < hd; d0 += 4) {
        const int total_items = 4 * cnt;
        for (int idx = tid; idx < total_items; idx += 256) {
            const int dd = idx & 3;
            const int w = idx >> 2;
            const size_t off = ((size_t)h * gist_buf_cap + order[w]) * hd + (d0 + dd);
            s_kv_tile[dd][w] = (uint32_t)gist_k[off] | ((uint32_t)gist_v[off] << 16);
        }
        __syncthreads();
        for (int idx = tid; idx < total_items; idx += 256) {
            const int dd = idx & 3;
            const int w = idx >> 2;
            const size_t off = ((size_t)h * gist_buf_cap + w) * hd + (d0 + dd);
            const uint32_t packed = s_kv_tile[dd][w];
            gist_k[off] = (uint16_t)(packed & 0xFFFFu);
            gist_v[off] = (uint16_t)(packed >> 16);
        }
        __syncthreads();
    }

    float* s_meta = reinterpret_cast<float*>(&s_kv_tile[0][0]);
    for (int w = tid; w < cnt; w += 256) {
        const int src_i = order[w];
        s_meta[w]            = gist_mass[(size_t)h * gist_buf_cap + src_i];
        s_meta[1024 + w]     = gist_pos[(size_t)h * gist_buf_cap + src_i];
        s_meta[2 * 1024 + w] = gist_read[(size_t)h * gist_buf_cap + src_i];
    }
    __syncthreads();
    for (int w = tid; w < cnt; w += 256) {
        gist_mass[(size_t)h * gist_buf_cap + w] = s_meta[w];
        gist_pos[(size_t)h * gist_buf_cap + w]  = s_meta[1024 + w];
        gist_read[(size_t)h * gist_buf_cap + w] = s_meta[2 * 1024 + w];
    }
}

__device__ __forceinline__ void d_compute_frame_meta(
    int h, int tid,
    float* __restrict__ frame_pos, float* __restrict__ frame_mass, int32_t* __restrict__ frame_tier,
    const float* __restrict__ anc_pos, const float* __restrict__ gist_mass, const float* __restrict__ gist_pos,
    const float* __restrict__ br_pos, const float* __restrict__ win_pos,
    int anc_cap, int gist_buf_cap, int br_cap, int win_cap, int act_cap,
    int n_anc, int n_gist, int n_rec, int n_br, int n_win, int win_head,
    int A_cfg, int S_cfg, int64_t true_len, float (*s_scan)[1024]) {

    const int o_anc = 0, o_gist = o_anc + n_anc, o_rec = o_gist + n_gist, o_br = o_rec + n_rec, o_win = o_br + n_br;
    float* fp = frame_pos + (size_t)h * act_cap;
    float* fm = frame_mass + (size_t)h * act_cap;
    int32_t* ft = frame_tier + (size_t)h * act_cap;

    const bool identity = (true_len <= (int64_t)(A_cfg + S_cfg)) && (n_gist == 0) && (n_rec == 0);
    if (identity) {
        for (int i = tid; i < n_anc; i += 256) { fp[o_anc + i] = anc_pos[(size_t)h * anc_cap + i]; fm[o_anc + i] = 1.0f; ft[o_anc + i] = -1; }
        for (int i = tid; i < n_br;  i += 256) { fp[o_br  + i] = br_pos[(size_t)h * br_cap + i];   fm[o_br  + i] = 1.0f; ft[o_br  + i] = -1; }
        for (int i = tid; i < n_win; i += 256) {
            const int ws = (win_head + i) % win_cap;
            fp[o_win + i] = win_pos[(size_t)h * win_cap + ws];
            fm[o_win + i] = 1.0f;
            ft[o_win + i] = -1;
        }
        return;
    }

    const float frame_top = (float)(A_cfg + S_cfg - 1);
    for (int i = tid; i < n_anc; i += 256) { fp[o_anc + i] = (float)i; fm[o_anc + i] = 1.0f; ft[o_anc + i] = -1; }
    for (int i = tid; i < n_win; i += 256) { fp[o_win + i] = frame_top - (float)(n_win - 1 - i); fm[o_win + i] = 1.0f; ft[o_win + i] = -1; }
    const float br_top = frame_top - (float)n_win;
    for (int i = tid; i < n_br;  i += 256) { fp[o_br  + i] = br_top - (float)(n_br - 1 - i);     fm[o_br  + i] = 1.0f; ft[o_br  + i] = -1; }
    const float rec_top = br_top - (float)n_br;
    for (int i = tid; i < n_rec; i += 256) { fp[o_rec + i] = rec_top - (float)(n_rec - 1 - i);   fm[o_rec + i] = 1.0f; ft[o_rec + i] = -1; }

    if (n_gist > 0) {
        const float g_far = (float)n_anc;
        const float g_near = fmaxf(g_far, rec_top - (float)n_rec - 1.0f);
        const float wb = (float)(n_win + n_br);
        const float Lf = (float)true_len;
        const float* gp = gist_pos + (size_t)h * gist_buf_cap;
        const float* gm = gist_mass + (size_t)h * gist_buf_cap;
        const float D = fmaxf(Lf - gp[0] - wb, 1.0f);
        const int denom = (n_gist > 1) ? (n_gist - 1) : 1;
        const float gap = fminf(1.0f, (g_near - g_far) / (float)denom);

        for (int i = tid; i < n_gist; i += 256) {
            const float age = fmaxf(Lf - gp[i], wb);
            const float u = fminf(1.0f, fmaxf(0.0f, (age - wb) / D));
            const float prov = g_near - u * (g_near - g_far);
            const float lo = g_far + (float)i * gap;
            const float hi = g_near - (float)(n_gist - 1 - i) * gap;
            const float xp = fminf(hi, fmaxf(lo, prov));
            s_scan[0][i] = xp - (float)i * gap;
        }
        __syncthreads();

        int cur_b = 0;
        for (int off = 1; off < n_gist; off <<= 1) {
            const int nxt_b = cur_b ^ 1;
            for (int i = tid; i < n_gist; i += 256) {
                float v = s_scan[cur_b][i];
                if (i >= off) v = fmaxf(v, s_scan[cur_b][i - off]);
                s_scan[nxt_b][i] = v;
            }
            cur_b = nxt_b;
            __syncthreads();
        }

        for (int i = tid; i < n_gist; i += 256) {
            fp[o_gist + i] = s_scan[cur_b][i] + (float)i * gap;
            fm[o_gist + i] = gm[i];
            ft[o_gist + i] = i;
        }
    }
}

__global__ void __launch_bounds__(256)
k_sgf_calc_frame_pos(float* __restrict__ frame_pos, float* __restrict__ frame_mass, int32_t* __restrict__ frame_tier,
                     const float* __restrict__ anc_pos, const float* __restrict__ gist_mass, const float* __restrict__ gist_pos,
                     const float* __restrict__ br_pos, const float* __restrict__ win_pos,
                     int anc_cap, int gist_buf_cap, int br_cap, int win_cap, int act_cap,
                     int n_anc, const int32_t* __restrict__ d_ngist, int n_rec, int n_br, int n_win, int win_head,
                     int A_cfg, int S_cfg, int64_t true_len) {
    __shared__ float s_scan[2][1024];
    const int h = blockIdx.x;
    d_compute_frame_meta(h, threadIdx.x, frame_pos, frame_mass, frame_tier,
                         anc_pos, gist_mass, gist_pos, br_pos, win_pos,
                         anc_cap, gist_buf_cap, br_cap, win_cap, act_cap,
                         n_anc, d_ngist[h], n_rec, n_br, n_win, win_head, A_cfg, S_cfg, true_len, s_scan);
}

__device__ __forceinline__ void d_materialize_cell_kv(
    int h, int c, int tid,
    uint16_t* __restrict__ act_k, uint16_t* __restrict__ act_v,
    const float* __restrict__ frame_pos, const float* __restrict__ inv_freq,
    const uint16_t* __restrict__ anc_k, const uint16_t* __restrict__ anc_v,
    const uint16_t* __restrict__ gist_k, const uint16_t* __restrict__ gist_v,
    const uint16_t* __restrict__ rec_k, const uint16_t* __restrict__ rec_v,
    const uint16_t* __restrict__ br_k, const uint16_t* __restrict__ br_v,
    const uint16_t* __restrict__ win_k, const uint16_t* __restrict__ win_v,
    int anc_cap, int gist_buf_cap, int rec_cap, int br_cap, int win_cap, int act_cap,
    int n_anc, int n_gist, int n_rec, int n_br, int n_win, int win_head) {

    const int n_tot = n_anc + n_gist + n_rec + n_br + n_win;
    if (c >= n_tot) return;

    const uint16_t *sk = nullptr, *sv = nullptr;
    if (c < n_anc) {
        sk = anc_k + ((size_t)h * anc_cap + c) * 256;
        sv = anc_v + ((size_t)h * anc_cap + c) * 256;
    } else if (c < n_anc + n_gist) {
        const int idx = c - n_anc;
        sk = gist_k + ((size_t)h * gist_buf_cap + idx) * 256;
        sv = gist_v + ((size_t)h * gist_buf_cap + idx) * 256;
    } else if (c < n_anc + n_gist + n_rec) {
        const int idx = c - (n_anc + n_gist);
        sk = rec_k + ((size_t)h * rec_cap + idx) * 256;
        sv = rec_v + ((size_t)h * rec_cap + idx) * 256;
    } else if (c < n_anc + n_gist + n_rec + n_br) {
        const int idx = c - (n_anc + n_gist + n_rec);
        sk = br_k + ((size_t)h * br_cap + idx) * 256;
        sv = br_v + ((size_t)h * br_cap + idx) * 256;
    } else {
        const int idx = (win_head + (c - (n_anc + n_gist + n_rec + n_br))) % win_cap;
        sk = win_k + ((size_t)h * win_cap + idx) * 256;
        sv = win_v + ((size_t)h * win_cap + idx) * 256;
    }

    uint16_t* dk = act_k + ((size_t)h * act_cap + c) * 256;
    uint16_t* dv = act_v + ((size_t)h * act_cap + c) * 256;

    reinterpret_cast<uint32_t*>(dv)[tid] = reinterpret_cast<const uint32_t*>(sv)[tid];

    if (tid < 32) {
        float sn, cs;
        sincosf(frame_pos[(size_t)h * act_cap + c] * inv_freq[tid], &sn, &cs);
        const float a = K::f32_from_f16(sk[tid]);
        const float b = K::f32_from_f16(sk[tid + 32]);
        dk[tid]      = K::f16_from_f32(a * cs - b * sn);
        dk[tid + 32] = K::f16_from_f32(a * sn + b * cs);
    } else {
        dk[32 + tid]  = sk[32 + tid];
        dk[128 + tid] = sk[128 + tid];
    }
}

__global__ void __launch_bounds__(128)
k_sgf_materialize_framed_kv(uint16_t* __restrict__ act_k, uint16_t* __restrict__ act_v,
                            const float* __restrict__ frame_pos, const float* __restrict__ inv_freq,
                            const uint16_t* __restrict__ anc_k, const uint16_t* __restrict__ anc_v,
                            const uint16_t* __restrict__ gist_k, const uint16_t* __restrict__ gist_v,
                            const uint16_t* __restrict__ rec_k, const uint16_t* __restrict__ rec_v,
                            const uint16_t* __restrict__ br_k, const uint16_t* __restrict__ br_v,
                            const uint16_t* __restrict__ win_k, const uint16_t* __restrict__ win_v,
                            int anc_cap, int gist_buf_cap, int rec_cap, int br_cap, int win_cap, int act_cap,
                            int n_anc, const int32_t* __restrict__ d_ngist, int n_rec, int n_br, int n_win, int win_head) {
    const int h = blockIdx.y;
    d_materialize_cell_kv(h, blockIdx.x, threadIdx.x, act_k, act_v, frame_pos, inv_freq,
                          anc_k, anc_v, gist_k, gist_v, rec_k, rec_v, br_k, br_v, win_k, win_v,
                          anc_cap, gist_buf_cap, rec_cap, br_cap, win_cap, act_cap,
                          n_anc, d_ngist[h], n_rec, n_br, n_win, win_head);
}

__global__ void k_sgf_decay_read(float* __restrict__ gist_read, int gist_buf_cap, const int32_t* __restrict__ d_ngist, float decay) {
    const int h = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d_ngist[h]) gist_read[(size_t)h * gist_buf_cap + i] *= decay;
}

__global__ void __launch_bounds__(128)
k_sgf_attend_prefill_qtiled(const float* __restrict__ q_normed, const float* __restrict__ q_proj_raw,
                            const uint16_t* __restrict__ act_k, const uint16_t* __restrict__ act_v,
                            const float* __restrict__ frame_pos, const float* __restrict__ frame_mass,
                            const int32_t* __restrict__ frame_tier, float* __restrict__ gist_read,
                            const float* __restrict__ inv_freq, const int32_t* __restrict__ d_ngist,
                            float* __restrict__ out,
                            int nh, int nkv, int act_cap, int gist_buf_cap,
                            int n_anc, int n_rec, int n_br, int n_win, int m_sub, float mass_alpha) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (qh >= nh || q_base >= m_sub) return;

    const int rem_q = m_sub - q_base;
    const int nq = (rem_q < 4) ? rem_q : 4;
    const int gqa_rep = nh / nkv;
    const int kvh = qh / gqa_rep;
    const int n_gist = d_ngist[kvh];
    const int n_tot = n_anc + n_gist + n_rec + n_br + n_win;

    const float* fp = frame_pos + (size_t)kvh * act_cap;
    const float* fm = frame_mass + (size_t)kvh * act_cap;
    const int32_t* ft = frame_tier + (size_t)kvh * act_cap;
    const uint16_t* hk = act_k + (size_t)kvh * act_cap * 256;
    const uint16_t* hv = act_v + (size_t)kvh * act_cap * 256;

    __shared__ float s_q[4][256];
    if (warp < nq) {
        const int q_idx = q_base + warp;
        const int causal_last = n_tot - m_sub + q_idx;
        const float* q_in = q_normed + ((size_t)q_idx * nh + qh) * 256;
        const float scale = 0.0625f;
        float sn, cs;
        sincosf(fp[causal_last] * inv_freq[lane], &sn, &cs);
        const float a = q_in[lane];
        const float b = q_in[lane + 32];
        s_q[warp][lane]      = (a * cs - b * sn) * scale;
        s_q[warp][lane + 32] = (a * sn + b * cs) * scale;
        #pragma unroll
        for (int k = 2; k < 8; ++k) {
            s_q[warp][lane + 32 * k] = q_in[lane + 32 * k] * scale;
        }
    }
    __syncthreads();

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8] = {{0.0f}};

    const int common_end = n_tot - m_sub + q_base;
    const int max_end = common_end + nq - 1;

    for (int c = warp; c <= max_end; c += 4) {
        const uint16_t* kr = hk + (size_t)c * 256;
        const uint16_t* vr = hv + (size_t)c * 256;
        float kv[8], vv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            kv[k] = K::f32_from_f16(kr[lane + 32 * k]);
            vv[k] = K::f32_from_f16(vr[lane + 32 * k]);
        }
        const float mc = fm[c];
        const float mbias = (mc > 1.0f) ? (mass_alpha * __logf(mc)) : 0.0f;

        #pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            if (qq < nq && c <= common_end + qq) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) dot += s_q[qq][lane + 32 * k] * kv[k];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                dot += mbias;

                const float mn = fmaxf(m_max[qq], dot);
                const float al = __expf(m_max[qq] - mn);
                const float be = __expf(dot - mn);
                m_max[qq] = mn;
                l_sum[qq] = l_sum[qq] * al + be;
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[qq][k] = acc[qq][k] * al + be * vv[k];

                if (lane == 0 && (q_base + qq == m_sub - 1) && (qh % gqa_rep) == 0) {
                    const int g_idx = ft[c];
                    if (g_idx >= 0 && be > 0.10f * l_sum[qq]) {
                        atomicAdd(&gist_read[(size_t)kvh * gist_buf_cap + g_idx], 0.25f * (be / fmaxf(l_sum[qq], 1e-6f)));
                    }
                }
            }
        }
    }

    __shared__ float s_wacc[4][4][256];
    __shared__ float s_wm[4][4], s_wl[4][4];
    #pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
        if (qq < nq) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_wacc[qq][warp][lane + 32 * k] = acc[qq][k];
            if (lane == 0) {
                s_wm[qq][warp] = m_max[qq];
                s_wl[qq][warp] = l_sum[qq];
            }
        }
    }
    __syncthreads();

    if (warp < nq) {
        const int qq = warp;
        const int q_idx = q_base + qq;
        float gm = -1e30f, gl = 0.0f;
        float gacc[8] = {0.0f};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = s_wl[qq][w];
            if (lw <= 0.0f) continue;
            const float mw = s_wm[qq][w];
            const float mn = fmaxf(gm, mw);
            const float a1 = __expf(gm - mn);
            const float a2 = __expf(mw - mn);
            gm = mn;
            gl = gl * a1 + lw * a2;
            #pragma unroll
            for (int k = 0; k < 8; ++k) gacc[k] = gacc[k] * a1 + s_wacc[qq][w][lane + 32 * k] * a2;
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float* gate_row = q_proj_raw + ((size_t)q_idx * nh + qh) * 512 + 256;
        float* out_row = out + ((size_t)q_idx * nh + qh) * 256;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const float sig = 1.0f / (1.0f + __expf(-gate_row[d]));
            out_row[d] = (gacc[k] * inv_l) * sig;
        }
    }
}

__global__ void __launch_bounds__(256)
k_sgf_decode_append_dev(uint16_t* __restrict__ anc_k, uint16_t* __restrict__ anc_v, float* __restrict__ anc_pos,
                        uint16_t* __restrict__ win_k, uint16_t* __restrict__ win_v, float* __restrict__ win_pos, uint8_t* __restrict__ win_sink,
                        uint16_t* __restrict__ br_k, uint16_t* __restrict__ br_v, float* __restrict__ br_pos, uint8_t* __restrict__ br_sink,
                        const float* __restrict__ k_normed, const float* __restrict__ v_proj,
                        const SgfDecodeStepDev* __restrict__ step, const uint8_t* __restrict__ d_sink,
                        int anc_cap, int win_cap, int br_cap, int hd) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const SgfDecodeStepDev s = *step;
    if (s.to_anc) {
        if (d < hd) {
            const size_t dst = ((size_t)h * anc_cap + s.dst_slot) * hd + d;
            anc_k[dst] = K::f16_from_f32(k_normed[(size_t)h * hd + d]);
            anc_v[dst] = K::f16_from_f32(v_proj[(size_t)h * hd + d]);
            if (d == 0) anc_pos[(size_t)h * anc_cap + s.dst_slot] = s.pos0;
        }
        return;
    }
    if (s.overflow == 1 && br_cap > 0 && br_k != nullptr && d < hd) {
        const size_t w0 = ((size_t)h * win_cap + s.old_win_head) * hd + d;
        const size_t b0 = ((size_t)h * br_cap + s.br_start) * hd + d;
        br_k[b0] = win_k[w0];
        br_v[b0] = win_v[w0];
        if (d == 0) {
            br_pos[(size_t)h * br_cap + s.br_start] = win_pos[(size_t)h * win_cap + s.old_win_head];
            if (h == 0 && br_sink && win_sink) br_sink[s.br_start] = win_sink[s.old_win_head];
        }
    }
    __syncthreads();
    if (d < hd) {
        const size_t dst = ((size_t)h * win_cap + s.dst_slot) * hd + d;
        win_k[dst] = K::f16_from_f32(k_normed[(size_t)h * hd + d]);
        win_v[dst] = K::f16_from_f32(v_proj[(size_t)h * hd + d]);
        if (d == 0) {
            win_pos[(size_t)h * win_cap + s.dst_slot] = s.pos0;
            if (h == 0 && win_sink) win_sink[s.dst_slot] = d_sink ? d_sink[0] : 0;
        }
    }
}

__global__ void __launch_bounds__(256)
k_sgf_calc_frame_pos_dev(float* __restrict__ frame_pos, float* __restrict__ frame_mass, int32_t* __restrict__ frame_tier,
                         const float* __restrict__ anc_pos, const float* __restrict__ gist_mass, const float* __restrict__ gist_pos,
                         const float* __restrict__ br_pos, const float* __restrict__ win_pos,
                         int anc_cap, int gist_buf_cap, int br_cap, int win_cap, int act_cap,
                         const SgfDecodeStepDev* __restrict__ step, const int32_t* __restrict__ d_ngist,
                         int A_cfg, int S_cfg) {
    __shared__ float s_scan[2][1024];
    const SgfDecodeStepDev s = *step;
    const int h = blockIdx.x;
    d_compute_frame_meta(h, threadIdx.x, frame_pos, frame_mass, frame_tier,
                         anc_pos, gist_mass, gist_pos, br_pos, win_pos,
                         anc_cap, gist_buf_cap, br_cap, win_cap, act_cap,
                         s.n_anc, d_ngist[h], s.n_rec, s.n_br, s.n_win, s.win_head, A_cfg, S_cfg, s.true_len, s_scan);
}

__global__ void __launch_bounds__(128)
k_sgf_materialize_framed_kv_dev(uint16_t* __restrict__ act_k, uint16_t* __restrict__ act_v,
                                const float* __restrict__ frame_pos, const float* __restrict__ inv_freq,
                                const uint16_t* __restrict__ anc_k, const uint16_t* __restrict__ anc_v,
                                const uint16_t* __restrict__ gist_k, const uint16_t* __restrict__ gist_v,
                                const uint16_t* __restrict__ rec_k, const uint16_t* __restrict__ rec_v,
                                const uint16_t* __restrict__ br_k, const uint16_t* __restrict__ br_v,
                                const uint16_t* __restrict__ win_k, const uint16_t* __restrict__ win_v,
                                int anc_cap, int gist_buf_cap, int rec_cap, int br_cap, int win_cap, int act_cap,
                                const SgfDecodeStepDev* __restrict__ step, const int32_t* __restrict__ d_ngist) {
    const SgfDecodeStepDev s = *step;
    const int h = blockIdx.y;
    d_materialize_cell_kv(h, blockIdx.x, threadIdx.x, act_k, act_v, frame_pos, inv_freq,
                          anc_k, anc_v, gist_k, gist_v, rec_k, rec_v, br_k, br_v, win_k, win_v,
                          anc_cap, gist_buf_cap, rec_cap, br_cap, win_cap, act_cap,
                          s.n_anc, d_ngist[h], s.n_rec, s.n_br, s.n_win, s.win_head);
}

__global__ void __launch_bounds__(128)
k_sgf_attend_decode_warp_part(const float* __restrict__ q_normed,
                              const uint16_t* __restrict__ act_k, const uint16_t* __restrict__ act_v,
                              const float* __restrict__ frame_pos, const float* __restrict__ frame_mass,
                              const int32_t* __restrict__ frame_tier, float* __restrict__ gist_read,
                              const float* __restrict__ inv_freq, const int32_t* __restrict__ d_ngist,
                              const SgfDecodeStepDev* __restrict__ step, float* __restrict__ part_out,
                              int nh, int nkv, int act_cap, int gist_buf_cap, float mass_alpha) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (qh >= nh || sp >= kSgfDecodeSplits) return;

    const SgfDecodeStepDev s = *step;
    const int gqa_rep = nh / nkv;
    const int kvh = qh / gqa_rep;
    const int n_gist = d_ngist[kvh];
    const int n_tot = s.n_anc + n_gist + s.n_rec + s.n_br + s.n_win;
    const int causal_last = n_tot - 1;

    const int chunk = (n_tot + kSgfDecodeSplits - 1) / kSgfDecodeSplits;
    const int c_lo = sp * chunk;
    const int c_hi = (c_lo + chunk < n_tot) ? (c_lo + chunk) : n_tot;
    float* dst = part_out + (size_t)(qh * kSgfDecodeSplits + sp) * 258;
    if (c_lo >= c_hi) {
        if (warp == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[lane + 32 * k] = 0.0f;
            if (lane == 0) { dst[256] = -1e30f; dst[257] = 0.0f; }
        }
        return;
    }

    const float* fp = frame_pos + (size_t)kvh * act_cap;
    const float* fm = frame_mass + (size_t)kvh * act_cap;
    const int32_t* ft = frame_tier + (size_t)kvh * act_cap;
    const uint16_t* hk = act_k + (size_t)kvh * act_cap * 256;
    const uint16_t* hv = act_v + (size_t)kvh * act_cap * 256;

    const float* q_in = q_normed + (size_t)qh * 256;
    const float scale = 0.0625f;
    float qv[8];
    float q_sn, q_cs;
    sincosf(fp[causal_last] * inv_freq[lane], &q_sn, &q_cs);
    const float qa = q_in[lane], qb = q_in[lane + 32];
    qv[0] = (qa * q_cs - qb * q_sn) * scale;
    qv[1] = (qa * q_sn + qb * q_cs) * scale;
    #pragma unroll
    for (int k = 2; k < 8; ++k) qv[k] = q_in[lane + 32 * k] * scale;

    float m_max = -1e30f, l_sum = 0.0f;
    float acc[8] = {0.0f};

    for (int c = c_lo + warp; c < c_hi; c += 4) {
        const uint16_t* kr = hk + (size_t)c * 256;
        const uint16_t* vr = hv + (size_t)c * 256;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot += qv[k] * K::f32_from_f16(kr[lane + 32 * k]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

        const float mc = fm[c];
        if (mc > 1.0f) dot += mass_alpha * __logf(mc);

        const float mn = fmaxf(m_max, dot);
        const float al = __expf(m_max - mn);
        const float be = __expf(dot - mn);
        m_max = mn;
        l_sum = l_sum * al + be;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = acc[k] * al + be * K::f32_from_f16(vr[lane + 32 * k]);

        if (lane == 0 && (qh % gqa_rep) == 0) {
            const int g_idx = ft[c];
            if (g_idx >= 0 && be > 0.10f * l_sum) {
                atomicAdd(&gist_read[(size_t)kvh * gist_buf_cap + g_idx], 0.25f * (be / fmaxf(l_sum, 1e-6f)));
            }
        }
    }

    __shared__ float s_wacc[4][256];
    __shared__ float s_wm[4], s_wl[4];
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_wacc[warp][lane + 32 * k] = acc[k];
    if (lane == 0) { s_wm[warp] = m_max; s_wl[warp] = l_sum; }
    __syncthreads();

    if (warp == 0) {
        float gm = -1e30f, gl = 0.0f;
        float gacc[8] = {0.0f};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = s_wl[w];
            if (lw <= 0.0f) continue;
            const float mw = s_wm[w];
            const float mn = fmaxf(gm, mw);
            const float a1 = __expf(gm - mn);
            const float a2 = __expf(mw - mn);
            gm = mn;
            gl = gl * a1 + lw * a2;
            #pragma unroll
            for (int k = 0; k < 8; ++k) gacc[k] = gacc[k] * a1 + s_wacc[w][lane + 32 * k] * a2;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[lane + 32 * k] = gacc[k];
        if (lane == 0) { dst[256] = gm; dst[257] = gl; }
    }
}

__global__ void __launch_bounds__(256)
k_sgf_attend_splitk_merge(const float* __restrict__ part_out, const float* __restrict__ q_proj_raw,
                          float* __restrict__ out, int nh, int hd) {
    const int qh = blockIdx.x;
    const int d = threadIdx.x;
    if (qh >= nh || d >= hd) return;

    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kSgfDecodeSplits; ++sp) {
        const float* src = part_out + (size_t)(qh * kSgfDecodeSplits + sp) * (hd + 2);
        const float l_sp = src[hd + 1];
        if (l_sp <= 0.0f) continue;
        const float m_sp = src[hd];
        const float m_new = fmaxf(m_max, m_sp);
        const float a1 = __expf(m_max - m_new);
        const float a2 = __expf(m_sp - m_new);
        m_max = m_new;
        l_sum = l_sum * a1 + l_sp * a2;
        acc   = acc * a1 + src[d] * a2;
    }
    const float attn_val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const float gate_raw = q_proj_raw[(size_t)qh * (2 * hd) + hd + d];
    out[(size_t)qh * hd + d] = attn_val * (1.0f / (1.0f + __expf(-gate_raw)));
}

static void sgf_absorb_bridge_gpu_async(SgfLayerState& st, cudaStream_t stream) {
    if (st.n_bridge <= 0) return;
    const int gb = st.cfg.gist_buf_cap();
    const int bbuf = st.cfg.br_buf_cap();
    k_sgf_absorb_bridge_async<<<st.nkv, 256, 0, stream>>>(
        st.gist_k, st.gist_v, st.gist_mass, st.gist_pos, st.gist_read,
        st.br_k, st.br_v, st.br_pos, st.br_sink,
        gb, bbuf, st.hd, st.n_bridge, st.cfg.filter_sinks,
        st.d_gist_cnt, st.d_counters);
    const int max_passes = std::max(2, (st.n_bridge + 255) / 256 + 1);
    for (int p = 0; p < max_passes; ++p) {
        k_sgf_row_top4_warp<<<dim3((gb + 3) / 4, st.nkv), 128, 0, stream>>>(
            st.gist_k, st.gist_mass, st.gist_read, st.d_gist_cnt,
            st.merge_cost, gb, st.cfg.gist_cap, st.cfg.lambda_mass, st.cfg.lambda_read);
        k_sgf_merge_and_compact_async<<<st.nkv, 256, 0, stream>>>(
            st.gist_k, st.gist_v, st.gist_mass, st.gist_pos, st.gist_read,
            st.merge_cost, gb, st.cfg.gist_cap, st.hd, st.d_gist_cnt, st.d_counters, (p == max_passes - 1) ? 1 : 0);
    }
    st.n_bridge = 0;
}

}

bool sgf_layer_init(SgfLayerState& st, const AttnShape& s, const SgfConfig& cfg, double rope_theta,
                    cudaStream_t stream, std::string& err) {
    sgf_layer_free(st);
    if (s.hd != 256 || s.n_rot != 64 || s.nkv > 8) {
        err = "sgf_layer_init: unsupported attention geometry";
        return false;
    }
    if (cfg.gist_buf_cap() > 1024) {
        err = "sgf_layer_init: gist_buf_cap exceeds 1024";
        return false;
    }
    st.cfg = cfg;
    const int min_span = (cfg.gist_cap > 0)
        ? (cfg.recall_cap + cfg.bridge_cap + cfg.window_cap + 64)
        : std::max(1, cfg.window_cap);
    if (st.cfg.frame_span < min_span) st.cfg.frame_span = min_span;

    st.nkv = s.nkv;
    st.nh = s.nh;
    st.hd = s.hd;
    st.n_rot = s.n_rot;
    st.rope_theta = rope_theta;

    const size_t nkv = (size_t)s.nkv, nh = (size_t)s.nh, hd = (size_t)s.hd;
    const size_t A = (size_t)st.cfg.anchor_cap;
    const size_t GB = (size_t)st.cfg.gist_buf_cap();
    const size_t R = (size_t)st.cfg.recall_cap;
    const size_t B = (size_t)st.cfg.br_buf_cap();
    const size_t W = (size_t)st.cfg.window_cap;
    const size_t TOT = (size_t)st.cfg.total_buf_slots();

    size_t bytes = 0;
    auto add = [&](size_t b) { bytes += align256(b); };

    add(nkv * A * hd * 2); add(nkv * A * hd * 2); add(nkv * A * 4);
    add(nkv * GB * hd * 2); add(nkv * GB * hd * 2); add(nkv * GB * 4 * 3);
    add(nkv * R * hd * 2); add(nkv * R * hd * 2); add(nkv * R * 4);
    add(nkv * B * hd * 2); add(nkv * B * hd * 2); add(nkv * B * 4); add(B);
    add(nkv * W * hd * 2); add(nkv * W * hd * 2); add(nkv * W * 4); add(W);

    add(nkv * 8 * GB * 4);
    add(nkv * TOT * 4);
    add(nkv * TOT * 4);
    add(nkv * TOT * 4);
    add(nkv * TOT * hd * 2);
    add(nkv * TOT * hd * 2);
    add(nkv * 4);
    add(2 * sizeof(int64_t));
    add(kMaxSubSlice * nh * hd * 4);
    add(kMaxSubSlice * nkv * hd * 4);
    add(kMaxSubSlice * nh * hd * 4);
    add(kMaxSubSlice);
    add((s.n_rot / 2) * 4);
    add(sizeof(SgfDecodeStepDev));
    add(nh * kSgfDecodeSplits * (hd + 2) * 4);

    if (cudaMalloc(&st.arena, bytes) != cudaSuccess) {
        err = "sgf_layer_init: cudaMalloc failed";
        return false;
    }
    st.arena_bytes = bytes;
    uint8_t* p = static_cast<uint8_t*>(st.arena);
    auto take = [&](size_t b) -> void* { void* r = p; p += align256(b); return r; };

    st.anc_k = (uint16_t*)take(nkv * A * hd * 2);
    st.anc_v = (uint16_t*)take(nkv * A * hd * 2);
    st.anc_pos = (float*)take(nkv * A * 4);

    st.gist_k = (uint16_t*)take(nkv * GB * hd * 2);
    st.gist_v = (uint16_t*)take(nkv * GB * hd * 2);
    st.gist_mass = (float*)take(nkv * GB * 4 * 3);
    st.gist_pos = st.gist_mass + nkv * GB;
    st.gist_read = st.gist_pos + nkv * GB;

    st.rec_k = (uint16_t*)take(nkv * R * hd * 2);
    st.rec_v = (uint16_t*)take(nkv * R * hd * 2);
    st.rec_pos = (float*)take(nkv * R * 4);

    st.br_k = (uint16_t*)take(nkv * B * hd * 2);
    st.br_v = (uint16_t*)take(nkv * B * hd * 2);
    st.br_pos = (float*)take(nkv * B * 4);
    st.br_sink = (uint8_t*)take(B);

    st.win_k = (uint16_t*)take(nkv * W * hd * 2);
    st.win_v = (uint16_t*)take(nkv * W * hd * 2);
    st.win_pos = (float*)take(nkv * W * 4);
    st.win_sink = (uint8_t*)take(W);

    st.merge_cost = (float*)take(nkv * 8 * GB * 4);
    st.frame_pos = (float*)take(nkv * TOT * 4);
    st.frame_mass = (float*)take(nkv * TOT * 4);
    st.frame_tier = (int32_t*)take(nkv * TOT * 4);
    st.act_k = (uint16_t*)take(nkv * TOT * hd * 2);
    st.act_v = (uint16_t*)take(nkv * TOT * hd * 2);
    st.d_gist_cnt = (int32_t*)take(nkv * 4);
    st.d_counters = (int64_t*)take(2 * sizeof(int64_t));

    st.q_normed = (float*)take(kMaxSubSlice * nh * hd * 4);
    st.k_normed = (float*)take(kMaxSubSlice * nkv * hd * 4);
    st.attn_out = (float*)take(kMaxSubSlice * nh * hd * 4);
    st.d_sink_in = (uint8_t*)take(kMaxSubSlice);
    st.d_inv_freq = (float*)take((s.n_rot / 2) * 4);
    st.d_dec_step = (SgfDecodeStepDev*)take(sizeof(SgfDecodeStepDev));
    st.d_split_part = (float*)take(nh * kSgfDecodeSplits * (hd + 2) * 4);

    std::vector<float> inv_f(s.n_rot / 2);
    for (int i = 0; i < s.n_rot / 2; ++i) {
        inv_f[i] = static_cast<float>(std::pow(rope_theta, -2.0 * i / static_cast<double>(s.n_rot)));
    }
    cudaMemcpyAsync(st.d_inv_freq, inv_f.data(), inv_f.size() * 4, cudaMemcpyHostToDevice, stream);
    sgf_layer_reset(st, stream);
    return true;
}

void sgf_layer_free(SgfLayerState& st) {
    if (st.arena) cudaFree(st.arena);
    st = SgfLayerState{};
}

void sgf_layer_reset(SgfLayerState& st, cudaStream_t stream) {
    st.true_len = 0;
    st.n_anchor = 0;
    for (int h = 0; h < 8; ++h) st.n_gist[h] = 0;
    st.n_recall = 0;
    st.n_bridge = 0;
    st.n_window = 0;
    st.win_head = 0;
    st.total_merges = 0;
    st.sinks_filtered = 0;
    if (st.d_gist_cnt) cudaMemsetAsync(st.d_gist_cnt, 0, st.nkv * 4, stream);
    if (st.d_counters) cudaMemsetAsync(st.d_counters, 0, 2 * sizeof(int64_t), stream);
}

void sgf_layer_clear_recall(SgfLayerState& st) {
    st.n_recall = 0;
}

bool sgf_attn_run(SgfLayerState& st, const AttnWeights& w, const float* q_proj, const float* k_proj, const float* v_proj,
                  int N, const uint8_t* sink_flags, float* out, cudaStream_t stream, std::string& err) {
    if (N <= 0) return true;
    const int base_lim = (st.cfg.gist_cap > 0 && st.cfg.br_buf_cap() > 0)
        ? std::min({kMaxSubSlice, st.cfg.br_buf_cap(), std::max(1, st.cfg.window_cap)})
        : std::min(kMaxSubSlice, std::max(1, st.cfg.window_cap));

    int done = 0;
    while (done < N) {
        const bool to_anchor = (st.true_len < st.cfg.anchor_cap) && (st.n_anchor < st.cfg.anchor_cap) &&
                               (st.n_recall == 0) && (st.n_window == 0);
        int m = N - done;
        if (to_anchor) {
            m = std::min({m, kMaxSubSlice, st.cfg.anchor_cap - st.n_anchor});
        } else if (st.n_window < st.cfg.window_cap && (st.n_window + m <= st.cfg.window_cap)) {
            m = std::min(m, kMaxSubSlice);
        } else {
            m = std::min(m, base_lim);
        }

        const float* q_sub = q_proj + (size_t)done * st.nh * 2 * st.hd;
        const float* k_sub = k_proj + (size_t)done * st.nkv * st.hd;
        const float* v_sub = v_proj + (size_t)done * st.nkv * st.hd;
        float* out_sub = out + (size_t)done * st.nh * st.hd;

        k_sgf_rmsnorm<<<m * st.nh, 256, 0, stream>>>(q_sub, 2 * st.hd, w.q_g, st.q_normed, m * st.nh, st.hd);
        k_sgf_rmsnorm<<<m * st.nkv, 256, 0, stream>>>(k_sub, st.hd, w.k_g, st.k_normed, m * st.nkv, st.hd);

        if (sink_flags) {
            cudaMemcpyAsync(st.d_sink_in, sink_flags + done, m, cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemsetAsync(st.d_sink_in, 0, m, stream);
        }

        const float pos0 = static_cast<float>(st.true_len);
        if (to_anchor) {
            k_sgf_append_linear<<<dim3(m, st.nkv), 256, 0, stream>>>(
                st.anc_k, st.anc_v, st.anc_pos, st.k_normed, v_sub,
                st.nkv, st.cfg.anchor_cap, st.hd, st.n_anchor, m, pos0);
            st.n_anchor += m;
        } else {
            if (st.n_window + m > st.cfg.window_cap) {
                const int overflow = (st.n_window + m) - st.cfg.window_cap;
                if (st.cfg.gist_cap > 0) {
                    const int bbuf = st.cfg.br_buf_cap();
                    if (st.n_bridge + overflow > bbuf) {
                        sgf_absorb_bridge_gpu_async(st, stream);
                    }
                    k_sgf_ring_evict_to_bridge<<<dim3(overflow, st.nkv), 256, 0, stream>>>(
                        st.win_k, st.win_v, st.win_pos, st.win_sink,
                        st.br_k, st.br_v, st.br_pos, st.br_sink,
                        st.cfg.window_cap, bbuf, st.hd, st.win_head, st.n_bridge, overflow);
                    st.n_bridge += overflow;
                    if (st.n_bridge >= st.cfg.bridge_cap) {
                        sgf_absorb_bridge_gpu_async(st, stream);
                    }
                }
                st.win_head = (st.win_head + overflow) % st.cfg.window_cap;
                st.n_window -= overflow;
            }
            k_sgf_ring_append_win<<<dim3(m, st.nkv), 256, 0, stream>>>(
                st.win_k, st.win_v, st.win_pos, st.win_sink,
                st.k_normed, v_sub, st.d_sink_in,
                st.nkv, st.cfg.window_cap, st.hd, st.win_head, st.n_window, m, pos0);
            st.n_window += m;
        }
        st.true_len += m;

        const int act_cap = st.cfg.total_buf_slots();
        const int bbuf = st.cfg.br_buf_cap();
        k_sgf_calc_frame_pos<<<st.nkv, 256, 0, stream>>>(
            st.frame_pos, st.frame_mass, st.frame_tier,
            st.anc_pos, st.gist_mass, st.gist_pos, st.br_pos, st.win_pos,
            st.cfg.anchor_cap, st.cfg.gist_buf_cap(), bbuf, st.cfg.window_cap, act_cap,
            st.n_anchor, st.d_gist_cnt, st.n_recall, st.n_bridge, st.n_window, st.win_head,
            st.cfg.anchor_cap, st.cfg.frame_span, st.true_len);

        k_sgf_materialize_framed_kv<<<dim3(act_cap, st.nkv), 128, 0, stream>>>(
            st.act_k, st.act_v, st.frame_pos, st.d_inv_freq,
            st.anc_k, st.anc_v, st.gist_k, st.gist_v, st.rec_k, st.rec_v, st.br_k, st.br_v, st.win_k, st.win_v,
            st.cfg.anchor_cap, st.cfg.gist_buf_cap(), st.cfg.recall_cap, bbuf, st.cfg.window_cap, act_cap,
            st.n_anchor, st.d_gist_cnt, st.n_recall, st.n_bridge, st.n_window, st.win_head);

        if (st.cfg.gist_buf_cap() > 0) {
            k_sgf_decay_read<<<dim3((st.cfg.gist_buf_cap() + 127) / 128, st.nkv), 128, 0, stream>>>(
                st.gist_read, st.cfg.gist_buf_cap(), st.d_gist_cnt, st.cfg.read_decay);
        }

        k_sgf_attend_prefill_qtiled<<<dim3(st.nh, (m + 3) / 4), 128, 0, stream>>>(
            st.q_normed, q_sub, st.act_k, st.act_v, st.frame_pos, st.frame_mass, st.frame_tier, st.gist_read,
            st.d_inv_freq, st.d_gist_cnt, out_sub,
            st.nh, st.nkv, act_cap, st.cfg.gist_buf_cap(),
            st.n_anchor, st.n_recall, st.n_bridge, st.n_window, m, st.cfg.mass_alpha);

        done += m;
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("sgf_attn_run: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool sgf_prepare_decode_step(SgfLayerState& st, uint8_t sink_flag, cudaStream_t stream, std::string& err) {
    const bool to_anchor = (st.true_len < st.cfg.anchor_cap) && (st.n_anchor < st.cfg.anchor_cap) &&
                           (st.n_recall == 0) && (st.n_window == 0);
    SgfDecodeStepDev step{};
    step.pos0 = static_cast<float>(st.true_len);
    step.old_win_head = st.win_head;
    if (to_anchor) {
        step.to_anc = 1;
        step.dst_slot = st.n_anchor;
        st.n_anchor += 1;
    } else {
        step.to_anc = 0;
        if (st.n_window + 1 > st.cfg.window_cap) {
            if (st.cfg.gist_cap > 0 && st.n_bridge + 1 > st.cfg.bridge_cap) {
                sgf_absorb_bridge_gpu_async(st, stream);
            }
            step.overflow = 1;
            step.br_start = st.n_bridge;
            if (st.cfg.gist_cap > 0) st.n_bridge += 1;
            st.win_head = (st.win_head + 1) % st.cfg.window_cap;
            st.n_window -= 1;
        }
        step.dst_slot = (st.win_head + st.n_window) % st.cfg.window_cap;
        st.n_window += 1;
    }
    st.true_len += 1;
    step.win_head = st.win_head;
    step.n_anc = st.n_anchor;
    step.n_rec = st.n_recall;
    step.n_br = st.n_bridge;
    step.n_win = st.n_window;
    step.true_len = st.true_len;
    st.h_dec_step = step;
    st.h_dec_sink = sink_flag;
    cudaMemcpyAsync(st.d_dec_step, &st.h_dec_step, sizeof(SgfDecodeStepDev), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(st.d_sink_in, &st.h_dec_sink, 1, cudaMemcpyHostToDevice, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("sgf_prepare_decode_step: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool sgf_attn_decode_dev(SgfLayerState& st, const AttnWeights& w, const float* q_proj, const float* k_proj, const float* v_proj,
                         float* out, cudaStream_t stream, std::string& err) {
    const int act_cap = st.cfg.total_buf_slots();
    const int bbuf = st.cfg.br_buf_cap();
    k_sgf_rmsnorm<<<st.nh, 256, 0, stream>>>(q_proj, 2 * st.hd, w.q_g, st.q_normed, st.nh, st.hd);
    k_sgf_rmsnorm<<<st.nkv, 256, 0, stream>>>(k_proj, st.hd, w.k_g, st.k_normed, st.nkv, st.hd);
    k_sgf_decode_append_dev<<<st.nkv, 256, 0, stream>>>(
        st.anc_k, st.anc_v, st.anc_pos,
        st.win_k, st.win_v, st.win_pos, st.win_sink,
        st.br_k, st.br_v, st.br_pos, st.br_sink,
        st.k_normed, v_proj, st.d_dec_step, st.d_sink_in,
        st.cfg.anchor_cap, st.cfg.window_cap, bbuf, st.hd);
    k_sgf_calc_frame_pos_dev<<<st.nkv, 256, 0, stream>>>(
        st.frame_pos, st.frame_mass, st.frame_tier,
        st.anc_pos, st.gist_mass, st.gist_pos, st.br_pos, st.win_pos,
        st.cfg.anchor_cap, st.cfg.gist_buf_cap(), bbuf, st.cfg.window_cap, act_cap,
        st.d_dec_step, st.d_gist_cnt, st.cfg.anchor_cap, st.cfg.frame_span);
    k_sgf_materialize_framed_kv_dev<<<dim3(act_cap, st.nkv), 128, 0, stream>>>(
        st.act_k, st.act_v, st.frame_pos, st.d_inv_freq,
        st.anc_k, st.anc_v, st.gist_k, st.gist_v, st.rec_k, st.rec_v, st.br_k, st.br_v, st.win_k, st.win_v,
        st.cfg.anchor_cap, st.cfg.gist_buf_cap(), st.cfg.recall_cap, bbuf, st.cfg.window_cap, act_cap,
        st.d_dec_step, st.d_gist_cnt);
    if (st.cfg.gist_buf_cap() > 0) {
        k_sgf_decay_read<<<dim3((st.cfg.gist_buf_cap() + 127) / 128, st.nkv), 128, 0, stream>>>(
            st.gist_read, st.cfg.gist_buf_cap(), st.d_gist_cnt, st.cfg.read_decay);
    }
    k_sgf_attend_decode_warp_part<<<dim3(st.nh, kSgfDecodeSplits), 128, 0, stream>>>(
        st.q_normed, st.act_k, st.act_v, st.frame_pos, st.frame_mass, st.frame_tier, st.gist_read,
        st.d_inv_freq, st.d_gist_cnt, st.d_dec_step, st.d_split_part,
        st.nh, st.nkv, act_cap, st.cfg.gist_buf_cap(), st.cfg.mass_alpha);
    k_sgf_attend_splitk_merge<<<st.nh, 256, 0, stream>>>(
        st.d_split_part, q_proj, out, st.nh, st.hd);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("sgf_attn_decode_dev: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool sgf_capture_to_recall(SgfLayerState& dst, const AttnWeights& w, const float* k_proj, const float* v_proj,
                           int total_N, int rec_offset, int rec_len, float orig_true_pos,
                           cudaStream_t stream, std::string& err) {
    if (rec_len <= 0 || rec_offset < 0 || rec_offset + rec_len > total_N) return true;
    const int room = dst.cfg.recall_cap - dst.n_recall;
    if (room <= 0) return true;
    const int keep = std::min(rec_len, room);
    const float* k_src = k_proj + (size_t)rec_offset * dst.nkv * dst.hd;
    const float* v_src = v_proj + (size_t)rec_offset * dst.nkv * dst.hd;

    int done = 0;
    while (done < keep) {
        const int m = std::min(kMaxSubSlice, keep - done);
        k_sgf_rmsnorm<<<m * dst.nkv, 256, 0, stream>>>(
            k_src + (size_t)done * dst.nkv * dst.hd, dst.hd, w.k_g, dst.k_normed, m * dst.nkv, dst.hd);
        k_sgf_append_linear<<<dim3(m, dst.nkv), 256, 0, stream>>>(
            dst.rec_k, dst.rec_v, dst.rec_pos,
            dst.k_normed, v_src + (size_t)done * dst.nkv * dst.hd,
            dst.nkv, dst.cfg.recall_cap, dst.hd, dst.n_recall + done, m, orig_true_pos + (float)done);
        done += m;
    }
    dst.n_recall += keep;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("sgf_capture_to_recall: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

SgfStats sgf_layer_stats(const SgfLayerState& st) {
    if (st.d_gist_cnt && st.nkv > 0) {
        int32_t h_cnt[8] = {0};
        cudaMemcpy(h_cnt, st.d_gist_cnt, st.nkv * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (int h = 0; h < st.nkv; ++h) st.n_gist[h] = h_cnt[h];
    }
    if (st.d_counters) {
        int64_t h_c[2] = {0, 0};
        cudaMemcpy(h_c, st.d_counters, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost);
        st.total_merges = h_c[0];
        st.sinks_filtered = h_c[1];
    }
    SgfStats s;
    s.true_len = st.true_len;
    s.n_anchor = st.n_anchor;
    s.n_gist = *std::max_element(st.n_gist, st.n_gist + st.nkv);
    s.n_recall = st.n_recall;
    s.n_bridge = st.n_bridge;
    s.n_window = st.n_window;
    s.total_merges = st.total_merges;
    s.sinks_filtered = st.sinks_filtered;
    const size_t nkv = (size_t)st.nkv, hd = (size_t)st.hd;
    const size_t active_cap = (size_t)(st.cfg.anchor_cap + st.cfg.gist_cap + st.cfg.recall_cap + st.cfg.bridge_cap + st.cfg.window_cap);
    s.resident_bytes = nkv * active_cap * (hd * 2 * 2 + 12);
    return s;
}

}
