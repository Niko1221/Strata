// ling32_core.metal - the Ling-3.2-Air kernels for Apple Metal (compiled at run time; the prelude defines the model constants):
//   L32_D L32_H L32_HD L32_C (= H*HD) L32_KVL L32_NOPE L32_ROPE L32_VH L32_E L32_TOPK L32_I (routed intermediate) L32_NGROUP L32_TOPKG
//   L32_EPS L32_KDA_LB L32_SCALE (routed scaling factor)
// Same arithmetic as the CUDA kernels (ling32_kernels.cu / ling32_layers.cu), float32 throughout; reduction orders differ.

constexpr int sb_ct_(int c) { return c == 2 ? 70 : c == 3 ? 102 : c == 4 ? 134 : c == 5 ? 166 : c == 6 ? 198 : 262; }
// the latent cache is stored in 8 x 8 tiles ([key tile][dim tile][8 keys][8 dims], 576 / 8 = 72 dim tiles): a fragment of the matrix unit is 256 contiguous bytes
inline ulong cidx_(int j, int k) { return ((ulong)(j >> 3) * ((L32_KVL + L32_ROPE) / 8) + (k >> 3)) * 64 + (j & 7) * 8 + (k & 7); }
inline float sigmoidf_(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + exp(-x)); }
inline float bf16f_(ushort b) { return as_type<float>(uint(b) << 16); }

// all threads of the threadgroup must call; every thread gets the sum
inline float tg_sum(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    const uint nw = (nthreads + 31) >> 5;
    for (uint i = 0; i < nw; ++i) r += sm[i];
    return r;
}
inline float tg_max(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = -FLT_MAX;
    const uint nw = (nthreads + 31) >> 5;
    for (uint i = 0; i < nw; ++i) r = max(r, sm[i]);
    return r;
}

// ------------------------------------------------------------------------------------------------ S_K row dot
// 8 consecutive weights idx0..idx0+7 (idx0 % 8 == 0) of a superblock payload `pl` (even byte address) as floats (the code's centre already removed)
template <int CODE, bool CENTER = true>
inline void sk_load8(device const uchar* pl, int idx0, thread float* q) {
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + idx0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const char2 c = as_type<char2>(p[i]);
            q[2 * i] = float(c.x);
            q[2 * i + 1] = float(c.y);
        }
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const ushort u = *(device const ushort*)(pl + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = float((u >> (2 * j)) & 3);
        if (CODE == 3) {
            const uint hb = pl[64 + (idx0 >> 3)];
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 2);
        }
        const float half_ = CODE == 2 ? 1.5f : 3.5f;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (CENTER) q[j] -= half_;
        return;
    }
    device const ushort* p = (device const ushort*)(pl + (idx0 >> 1));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint u = p[i];
        q[4 * i + 0] = float(u & 15u);
        q[4 * i + 1] = float((u >> 4) & 15u);
        q[4 * i + 2] = float((u >> 8) & 15u);
        q[4 * i + 3] = float((u >> 12) & 15u);
    }
    if (CODE == 5) {
        const uint hb = pl[128 + (idx0 >> 3)];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 4);
    } else if (CODE == 6) {
        const uint h = *(device const ushort*)(pl + 128 + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((h >> (2 * j)) & 3u) << 4);
    }
    const float half_ = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (CENTER) q[j] -= half_;
}

template <int CODE>
inline void sk_load8_raw(device const uchar* pl, int idx0, thread float* q) { sk_load8<CODE, false>(pl, idx0, q); }

inline float sk_eff(device const uchar* blk, int g) {
    const float Dh = float(as_type<half>(*(device const ushort*)blk));
    return Dh * (float(blk[2 + g]) / 255.0f);
}

// a simdgroup computes NT token dot products of one weight row.  lane = (group g of 64 weights, 8 weights): one superblock per step.
template <int CODE, int NT>
inline void row_dot(device const uchar* rowp, int nsb, device const float* x, int K, int N, int t0, uint lane, thread float* acc) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    constexpr int SBB = sb_ct_(CODE);
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + sb * SBB;
        const float eff = sk_eff(blk, g);
        float q[8];
        sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            device const float4* xp = (device const float4*)(x + (ulong)(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            float s = q[0] * xa.x;
            s += q[1] * xa.y; s += q[2] * xa.z; s += q[3] * xa.w;
            s += q[4] * xb.x; s += q[5] * xb.y; s += q[6] * xb.z; s += q[7] * xb.w;
            acc[t] += eff * s;
        }
    }
}

template <int CODE, int NT>
kernel void gemv_sk(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                    constant int& rows [[buffer(3)]], constant int& K [[buffer(4)]], constant int& N [[buffer(5)]],
                    constant int& out_stride [[buffer(6)]], constant int& accumulate [[buffer(7)]],
                    uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const int t0 = int(gid.y) * NT, nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    row_dot<CODE, NT>(W + (ulong)row * nsb * sb_ct_(CODE), nsb, x, K, N, t0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) {
                device float* o = out + (ulong)(t0 + t) * out_stride + row;
                *o = accumulate ? *o + acc[t] : acc[t];
            }
    }
}
#define INST_GEMV(C, NT) template [[host_name("gemv_sk_" #C "_" #NT)]] kernel void gemv_sk<C, NT>(device const uchar*, device const float*, device float*, constant int&, constant int&, constant int&, constant int&, constant int&, uint2, uint);
INST_GEMV(2, 1) INST_GEMV(3, 1)
INST_GEMV(4, 1) INST_GEMV(4, 4) INST_GEMV(4, 16)
INST_GEMV(5, 1) INST_GEMV(5, 4) INST_GEMV(5, 16)
INST_GEMV(6, 1) INST_GEMV(6, 4) INST_GEMV(6, 16)
INST_GEMV(8, 1) INST_GEMV(8, 4) INST_GEMV(8, 16)

// float32 matrix [rows, K] (routers, b_proj, g_proj): out[t][row] = W_row . x_t
kernel void gemv_f32(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                     constant int& rows [[buffer(3)]], constant int& K [[buffer(4)]], constant int& N [[buffer(5)]],
                     uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const int t = int(gid.y);
    if (t >= N) return;
    // error-free dot product (fma product errors, TwoSum accumulation, compensated cross-lane sum): the routers decide near ties, a plain fp32 sum is off by ~1e-6
    float s = 0.0f, c = 0.0f;
    device const float4* wr = (device const float4*)(W + (ulong)row * K);
    device const float4* xr = (device const float4*)(x + (ulong)t * K);
    for (int i = int(lane); i < (K >> 2); i += 32) {
        const float4 w = wr[i], xv = xr[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = w[j] * xv[j];
            const float e = fma(w[j], xv[j], -p);
            const float s2 = s + p;
            const float bb = s2 - s;
            c += ((s - (s2 - bb)) + (p - bb)) + e;
            s = s2;
        }
    }
    for (ushort o = 16; o >= 1; o >>= 1) {
        const float so = simd_shuffle_xor(s, o), co = simd_shuffle_xor(c, o);
        const float s2 = s + so;
        const float bb = s2 - s;
        c = (c + co) + ((s - (s2 - bb)) + (so - bb));
        s = s2;
    }
    if (lane == 0) out[(ulong)t * rows + row] = s + c;
}

kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* gamma [[buffer(1)]], device float* y [[buffer(2)]],
                    constant int& D [[buffer(3)]], constant int& has_gamma [[buffer(4)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    device const float* xr = x + (ulong)t * D;
    device float* yr = y + (ulong)t * D;
    float ss = 0.0f;
    for (int i = int(tid); i < D; i += 256) ss += xr[i] * xr[i];
    ss = tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss / float(D) + L32_EPS);
    for (int i = int(tid); i < D; i += 256) yr[i] = xr[i] * r * (has_gamma ? gamma[i] : 1.0f);
}

kernel void embed_s8k(device const uchar* W [[buffer(0)]], device const int* ids [[buffer(1)]], device float* x [[buffer(2)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int nsb = L32_D >> 8;
    device const uchar* row = W + (ulong)ids[t] * nsb * 262;
    for (int i = int(tid); i < L32_D; i += 256) {
        device const uchar* blk = row + (i >> 8) * 262;
        const float eff = sk_eff(blk, (i & 255) >> 6);
        x[(ulong)t * L32_D + i] = float(as_type<char>(blk[6 + (i & 255)])) * eff;
    }
}

// FWHT-128 of a 128-block held 4 values per lane of a simdgroup (lane l: elements 4l..4l+3), the CPU loop's arithmetic
inline void fwht128_simd(thread float* v, uint lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}
kernel void fwht128_rows(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant int& n128 [[buffer(2)]],
                         uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int blk = int(gid) * 4 + int(tid >> 5);
    if (blk >= n128) return;
    const uint lane = tid & 31;
    const float4 f = *(device const float4*)(x + (ulong)blk * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht128_simd(v, lane);
    *(device float4*)(y + (ulong)blk * 128 + lane * 4) = float4(v[0], v[1], v[2], v[3]);
}

// ------------------------------------------------------------------------------------------------ SwiGLU (clamp AFTER silu: min(silu(g), lim) * clamp(u, -lim, lim); lim <= 0: none)
inline float swiglu1(float g, float u, float lim) {
    if (lim > 0.0f) return fmin(siluf_(g), lim) * fmax(-lim, fmin(u, lim));
    return siluf_(g) * u;
}
kernel void swiglu_k(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* out [[buffer(2)]],
                     constant int& I [[buffer(3)]], constant float& lim [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x), t = int(gid.y);
    if (i < I) out[(ulong)t * I + i] = swiglu1(g[(ulong)t * I + i], u[(ulong)t * I + i], lim);
}

// ------------------------------------------------------------------------------------------------ KDA
// the sequential recurrence with the causal conv / SiLU / L2 norm and the conv-history update folded in (N <= 16: decode, verify).  grid H, 128 threads.
//   S *= exp(g)[d];  pred = k^T S;  S += k (beta (v - pred))^T;  o = q^T S;  y = RMSNorm(o) * o_norm * sigmoid(g_raw)
kernel void kda_step_fused(device float* S [[buffer(0)]], device const float* proj [[buffer(1)]], device const float* qw [[buffer(2)]], device const float* kw [[buffer(3)]],
                           device const float* vw [[buffer(4)]], device float* hist [[buffer(5)]], device const float* beta_raw [[buffer(6)]], device const float* A_log [[buffer(7)]],
                           device const float* dt_bias [[buffer(8)]], device const float* o_norm [[buffer(9)]], device float* out [[buffer(10)]],
                           constant int& N [[buffer(11)]], constant int& ps [[buffer(12)]], device float* snap [[buffer(13)]], device float* ext [[buffer(14)]], constant int& ext_len [[buffer(15)]],
                           uint h [[threadgroup_position_in_grid]], uint v [[thread_index_in_threadgroup]]) {
    constexpr int HD = L32_HD, C = L32_C;
    const int c = int(h) * HD + int(v);
    threadgroup float sk[HD], sq[HD], sg[HD], sm[32];
    float s[HD];
    device float* Sh = S + (ulong)h * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[d * HD + v];
    const float a_exp = exp(A_log[h]);
    for (int t = 0; t < N; ++t) {
        float y[3];
#pragma unroll
        for (int which = 0; which < 3; ++which) {
            device const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + (ulong)c * 4;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float xx = idx >= 0 ? proj[(ulong)idx * ps + which * C + c] : hist[((ulong)which * C + c) * 3 + (3 + idx)];
                acc += w[j] * xx;
            }
            y[which] = siluf_(acc);
        }
        const float qs = tg_sum(y[0] * y[0], sm, v, HD), ks = tg_sum(y[1] * y[1], sm, v, HD);
        sq[v] = y[0] * (1.0f / sqrt(qs + 1e-6f)) * rsqrt(float(HD));
        sk[v] = y[1] * (1.0f / sqrt(ks + 1e-6f));
        sg[v] = exp(L32_KDA_LB * sigmoidf_(a_exp * (proj[(ulong)t * ps + 3 * C + c] + dt_bias[c])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = sigmoidf_(beta_raw[(ulong)t * L32_H + h]);
        const float vt = y[2];
        float pred = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] *= sg[d];
            pred += sk[d] * s[d];
        }
        const float delta = beta * (vt - pred);
        float o = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] += sk[d] * delta;
            o += sq[d] * s[d];
        }
        if (ext_len > 0 && t < N - 1) {   // speculative verify: the state after token t (a rejected tail restores from here)
            device float* sp = snap + (ulong)t * L32_H * HD * HD + (ulong)h * HD * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) sp[d * HD + v] = s[d];
        }
        const float ss = tg_sum(o * o, sm, v, HD);
        const float r = 1.0f / sqrt(ss / float(HD) + L32_EPS);
        out[(ulong)t * C + c] = o * r * o_norm[v] * sigmoidf_(proj[(ulong)t * ps + 4 * C + c]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[d * HD + v] = s[d];
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        device float* hp = hist + ((ulong)which * C + c) * 3;
        const float old[3] = {hp[0], hp[1], hp[2]};
        if (ext_len > 0) {   // speculative verify: the raw sequence [old history, the N rows] (any accepted prefix rebuilds its history from it)
            device float* e = ext + ((ulong)which * C + c) * ext_len;
            e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
            for (int i = 0; i < N; ++i) e[3 + i] = proj[(ulong)i * ps + which * C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = N - 3 + j;
            hp[j] = idx >= 0 ? proj[(ulong)idx * ps + which * C + c] : old[3 + idx];
        }
    }
}

// KDA conv + SiLU + L2 norm for a whole batch (grid (N, H), 128 threads), used by the chunk-parallel form
kernel void kda_prep(device const float* proj [[buffer(0)]], device const float* qw [[buffer(1)]], device const float* kw [[buffer(2)]], device const float* vw [[buffer(3)]],
                     device const float* hist [[buffer(4)]], device float* qn [[buffer(5)]], device float* kn [[buffer(6)]], device float* vc [[buffer(7)]],
                     constant int& ps [[buffer(8)]],
                     uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int HD = L32_HD, C = L32_C;
    const int t = int(gid.x), h = int(gid.y), c = h * HD + int(tid);
    threadgroup float sm[32];
    float y[3];
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        device const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + (ulong)c * 4;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t - 3 + j;
            const float xx = idx >= 0 ? proj[(ulong)idx * ps + which * C + c] : hist[((ulong)which * C + c) * 3 + (3 + idx)];
            acc += w[j] * xx;
        }
        y[which] = siluf_(acc);
    }
    const float qs = tg_sum(y[0] * y[0], sm, tid, HD), ks = tg_sum(y[1] * y[1], sm, tid, HD);
    const ulong o = (ulong)t * C + c;
    qn[o] = y[0] * (1.0f / sqrt(qs + 1e-6f)) * rsqrt(float(HD));
    kn[o] = y[1] * (1.0f / sqrt(ks + 1e-6f));
    vc[o] = y[2];
}
// new conv history = the last 3 raw values of [old history, batch]
kernel void kda_hist(device const float* proj [[buffer(0)]], device float* hist [[buffer(1)]], constant int& ps [[buffer(2)]], constant int& N [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), which = int(gid.y);
    if (c >= L32_C) return;
    device float* hp = hist + ((ulong)which * L32_C + c) * 3;
    const float old[3] = {hp[0], hp[1], hp[2]};
    float nw[3];
    for (int j = 0; j < 3; ++j) {
        const int idx = N - 3 + j;
        nw[j] = idx >= 0 ? proj[(ulong)idx * ps + which * L32_C + c] : old[3 + idx];
    }
    hp[0] = nw[0]; hp[1] = nw[1]; hp[2] = nw[2];
}

// chunk-parallel (UT / WY) form, CH-token chunks (see ling32_layers.cu kda_chunk_*): state-independent part per (head, chunk), then the sequential walk per head
#define KCH 8
#define KSCR (3 * KCH * L32_HD + 2 * KCH * KCH + KCH + L32_HD)
kernel void kda_chunk_pre(device const float* qn [[buffer(0)]], device const float* kn [[buffer(1)]], device const float* f_raw [[buffer(2)]], device const float* beta_raw [[buffer(3)]],
                          device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]], device float* scr [[buffer(6)]],
                          constant int& N [[buffer(7)]], constant int& fs [[buffer(8)]],
                          uint2 gid [[threadgroup_position_in_grid]], uint v [[thread_index_in_threadgroup]]) {
    constexpr int HD = L32_HD, CH = KCH, LD = HD + 1, C = L32_C, H = L32_H;
    const int h = int(gid.x), ci = int(gid.y);
    const int s0 = ci * CH, c = min(CH, N - s0);
    threadgroup float k_s[CH * LD], q_s[CH * LD], G_s[CH * LD], kE_s[CH * LD], qE_s[CH * LD], A_s[CH * CH], Aq_s[CH * CH], b_s[CH], eGl[HD];
    const float a_exp = exp(A_log[h]);
    float run = 0.0f;
#pragma unroll
    for (int t = 0; t < CH; ++t) {
        if (t < c) {
            const ulong tok = (ulong)(s0 + t);
            k_s[t * LD + v] = kn[tok * C + h * HD + v];
            q_s[t * LD + v] = qn[tok * C + h * HD + v];
            run += L32_KDA_LB * sigmoidf_(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
            G_s[t * LD + v] = run;
        }
    }
    if (int(v) < c) b_s[v] = sigmoidf_(beta_raw[(ulong)(s0 + int(v)) * H + h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = int(v); p < c * c; p += HD) {
        const int t = p / c, i = p % c;
        if (i > t) continue;
        float a = 0.0f, aq = 0.0f;
        for (int d = 0; d < HD; ++d) {
            const float kk = k_s[i * LD + d] * exp(G_s[t * LD + d] - G_s[i * LD + d]);
            a += k_s[t * LD + d] * kk;
            aq += q_s[t * LD + d] * kk;
        }
        A_s[t * CH + i] = (i < t) ? a : 0.0f;
        Aq_s[t * CH + i] = aq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float Gl = G_s[(c - 1) * LD + v];
        eGl[v] = exp(Gl);
        for (int t = 0; t < c; ++t) {
            const float e = exp(G_s[t * LD + v]), kv = k_s[t * LD + v];
            kE_s[t * LD + v] = kv * e;
            qE_s[t * LD + v] = q_s[t * LD + v] * e;
            k_s[t * LD + v] = kv * exp(Gl - G_s[t * LD + v]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* dst = scr + ((ulong)ci * H + h) * KSCR;
    for (int t = 0; t < c; ++t) {
        dst[t * HD + v] = kE_s[t * LD + v];
        dst[CH * HD + t * HD + v] = qE_s[t * LD + v];
        dst[2 * CH * HD + t * HD + v] = k_s[t * LD + v];
    }
    device float* dA = dst + 3 * CH * HD;
    for (int p = int(v); p < c * CH; p += HD) {
        dA[p] = A_s[p];
        dA[CH * CH + p] = Aq_s[p];
    }
    device float* dB = dA + 2 * CH * CH;
    if (int(v) < c) dB[v] = b_s[v];
    dB[CH + v] = eGl[v];
}

kernel void kda_chunk_seq(device float* S [[buffer(0)]], device const float* vc [[buffer(1)]], device const float* g_raw [[buffer(2)]], device const float* o_norm [[buffer(3)]],
                          device float* out [[buffer(4)]], device const float* scr [[buffer(5)]], constant int& N [[buffer(6)]], constant int& gs [[buffer(7)]],
                          uint h [[threadgroup_position_in_grid]], uint v [[thread_index_in_threadgroup]]) {
    constexpr int HD = L32_HD, CH = KCH, LD = HD + 1, C = L32_C, H = L32_H, NW = HD / 32;
    const int w = int(v >> 5), lane = int(v & 31);
    threadgroup float kE_s[CH * LD], qE_s[CH * LD], k_s[CH * LD], vc_s[CH * LD], A_s[CH * CH], Aq_s[CH * CH], b_s[CH], eGl[HD], parts[CH * NW], ssv[CH];
    float s[HD];
    device float* Sh = S + (ulong)h * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[d * HD + v];
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        device const float* src = scr + ((ulong)ci * H + h) * KSCR;
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                kE_s[t * LD + v] = src[t * HD + v];
                qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                vc_s[t * LD + v] = vc[(ulong)(s0 + t) * C + h * HD + v];
            }
        device const float* sA = src + 3 * CH * HD;
        for (int p = int(v); p < c * CH; p += HD) {
            A_s[p] = sA[p];
            Aq_s[p] = sA[CH * CH + p];
        }
        device const float* sB = sA + 2 * CH * CH;
        if (int(v) < c) b_s[v] = sB[v];
        eGl[v] = sB[CH + v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float U[CH];
        {
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) accd[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) accd[t] += kE_s[t * LD + d] * sd;
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                U[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                    const float bt = b_s[t];
                    U[t] = bt * (vc_s[t * LD + v] - accd[t]) - bt * sub;
                }
            }
        }
        float O[CH];
        {
#pragma unroll
            for (int t = 0; t < CH; ++t) O[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) O[t] += qE_s[t * LD + d] * sd;
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                if (t < c) {
                    float o = O[t];
#pragma unroll
                    for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                    O[t] = o;
                    const float wsum = simd_sum(o * o);
                    if (lane == 0) parts[t * NW + w] = wsum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = w; t < c; t += NW) {
            float r = 0.0f;
            if (lane == 0) for (int i = 0; i < NW; ++i) r += parts[t * NW + i];
            if (lane == 0) ssv[t] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                const float r = 1.0f / sqrt(ssv[t] / float(HD) + L32_EPS);
                const ulong tok = (ulong)(s0 + t);
                out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf_(g_raw[tok * gs + h * HD + v]);
            }
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            float acc = eGl[d] * s[d];
#pragma unroll
            for (int i = 0; i < CH; ++i)
                if (i < c) acc += k_s[i * LD + d] * U[i];
            s[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[d * HD + v] = s[d];
}

// ------------------------------------------------------------------------------------------------ absorbed MLA
// RoPE table: [pos][L32_ROPE/2] (cos, sin) float2, computed on the CPU in double
// MLA prep, part 1: per token the latent row (RMSNorm(ckv[:kvl]) * ln) and the rotated k_pe go to the cache row pos0 + t.  grid N, 256 threads
kernel void mla_prep_cache(device const float* ckv [[buffer(0)]], device const float* ln [[buffer(1)]], device float* cache [[buffer(2)]], device const float2* rope_cs [[buffer(3)]],
                           device const int* d_pos0 [[buffer(4)]], constant int& cs [[buffer(5)]], device half* kh [[buffer(6)]], device half* kl [[buffer(7)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE;
    threadgroup float sm[32];
    const int pos = *d_pos0 + int(t);
    device const float* cr = ckv + (ulong)t * cs;
    float ss = 0.0f;
    for (int i = int(tid); i < L32_KVL; i += 256) ss += cr[i] * cr[i];
    ss = tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss / float(L32_KVL) + L32_EPS);
    for (int i = int(tid); i < L32_KVL; i += 256) {
        const float v = cr[i] * r * ln[i];
        cache[cidx_(pos, i)] = v;
        const half hv = half(v);
        kh[(ulong)pos * W + i] = hv;
        kl[(ulong)pos * W + i] = half(v - float(hv));
    }
    for (int j = int(tid); j < L32_ROPE / 2; j += 256) {
        const float2 cs_ = rope_cs[(ulong)pos * (L32_ROPE / 2) + j];
        const float xe = cr[L32_KVL + 2 * j], xo = cr[L32_KVL + 2 * j + 1];
        const float ve = xe * cs_.x - xo * cs_.y, vo = xo * cs_.x + xe * cs_.y;
        cache[cidx_(pos, L32_KVL + 2 * j)] = ve;
        cache[cidx_(pos, L32_KVL + 2 * j + 1)] = vo;
        const half he = half(ve), ho = half(vo);
        kh[(ulong)pos * W + L32_KVL + 2 * j] = he; kl[(ulong)pos * W + L32_KVL + 2 * j] = half(ve - float(he));
        kh[(ulong)pos * W + L32_KVL + 2 * j + 1] = ho; kl[(ulong)pos * W + L32_KVL + 2 * j + 1] = half(vo - float(ho));
    }
}
// part 2: rotate the rope part of every head's query in place.  grid (N, H), 32 threads
kernel void mla_prep_q(device float* q [[buffer(0)]], device const float2* rope_cs [[buffer(1)]], device const int* d_pos0 [[buffer(2)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(gid.x), h = int(gid.y), pos = *d_pos0 + t;
    device float* qh = q + (ulong)t * L32_H * (L32_NOPE + L32_ROPE) + h * (L32_NOPE + L32_ROPE) + L32_NOPE;
    for (int j = int(tid); j < L32_ROPE / 2; j += 32) {
        const float2 cs_ = rope_cs[(ulong)pos * (L32_ROPE / 2) + j];
        device float* p = qh + 2 * j;
        const float xe = p[0], xo = p[1];
        p[0] = xe * cs_.x - xo * cs_.y;
        p[1] = xo * cs_.x + xe * cs_.y;
    }
}
// q_abs[t][h][k] = sum_d q_nope[t][h][d] * wk_b[h][d][k].  grid (N*H, kvl/128), 128 threads
kernel void mla_qabs(device const float* q [[buffer(0)]], device const ushort* wk [[buffer(1)]], device float* qabs [[buffer(2)]],
                     device const int* d_pos0 [[buffer(3)]], constant int& absmin [[buffer(4)]], constant int& Nq [[buffer(5)]],
                     uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq <= absmin) return;   // the expanded-form prefill attention handles this chunk (it needs no absorbed queries)
    const int th = int(gid.x), h = th % L32_H;
    threadgroup float qs[L32_NOPE];
    for (int d = int(tid); d < L32_NOPE; d += 128) qs[d] = q[(ulong)th * (L32_NOPE + L32_ROPE) + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k = int(gid.y) * 128 + int(tid);
    float acc = 0.0f;
    for (int d = 0; d < L32_NOPE; ++d) acc += qs[d] * bf16f_(wk[((ulong)h * L32_NOPE + d) * L32_KVL + k]);
    qabs[(ulong)th * L32_KVL + k] = acc;
}
// the same for decode / verify rows (N <= 4): one simdgroup per (row x head, tile of 128 latent dims), 4 consecutive latent dims per lane (one 8-byte load per weight row), the weight loads of 8 rows in flight;
// every output dimension keeps its own sequential sum over the 128 nope dims: bit-identical.  grid (N*H, KVL/128), 32 threads
kernel void mla_qabs_d(device const float* q [[buffer(0)]], device const ushort* wk [[buffer(1)]], device float* qabs [[buffer(2)]],
                       device const int* d_pos0 [[buffer(3)]], constant int& absmin [[buffer(4)]], constant int& Nq [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq <= absmin) return;
    const int th = int(gid.x), h = th % L32_H;
    threadgroup float qs[L32_NOPE];
    for (int d = int(tid); d < L32_NOPE; d += 32) qs[d] = q[(ulong)th * (L32_NOPE + L32_ROPE) + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k = int(gid.y) * 128 + int(tid) * 4;
    float4 acc = float4(0.0f);
    for (int d0 = 0; d0 < L32_NOPE; d0 += 8) {
        ushort4 w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) w[u] = *(device const ushort4*)(wk + ((ulong)h * L32_NOPE + d0 + u) * L32_KVL + k);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float qv = qs[d0 + u];
            acc.x += qv * bf16f_(w[u].x);
            acc.y += qv * bf16f_(w[u].y);
            acc.z += qv * bf16f_(w[u].z);
            acc.w += qv * bf16f_(w[u].w);
        }
    }
    *(device float4*)(qabs + (ulong)th * L32_KVL + k) = acc;
}
// combine the splits: ctx[th][k] = sum_s acc_s[k] e^(m_s - M) / sum_s l_s e^(m_s - M).  grid N*H, 256 threads
kernel void mla_attn_combine(device const float* part [[buffer(0)]], device float* ctx [[buffer(1)]], constant int& S [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                             constant int& reg_lo [[buffer(4)]], constant int& reg_hi [[buffer(5)]], constant int& kc [[buffer(6)]], uint th [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 < reg_lo || *d_pos0 >= reg_hi) return;   // the context regime of the attention kernel pair that wrote part
    device const float* pp = part + (ulong)th * S * (L32_KVL + 2);
    const int Seff = min(S, (*d_pos0 + int(th / L32_H) + kc) / kc);   // splits holding keys: ceil((pos0 + t + 1) / kc)
    threadgroup float w[1024];
    threadgroup float sm[32];
    threadgroup float lsum_s;
    if (Seff > 1024) {   // (more splits than the weight table: the plain version)
        float M = -FLT_MAX;
        for (int s = 0; s < Seff; ++s) M = max(M, pp[(ulong)s * (L32_KVL + 2) + L32_KVL]);
        float lsum = 0.0f;
        for (int s = 0; s < Seff; ++s) {
            const float ms = pp[(ulong)s * (L32_KVL + 2) + L32_KVL];
            lsum += pp[(ulong)s * (L32_KVL + 2) + L32_KVL + 1] * (ms > -FLT_MAX ? exp(ms - M) : 0.0f);
        }
        for (int r = 0; r < 2; ++r) {
            const int k = int(tid) + r * 256;
            float a = 0.0f;
            for (int s = 0; s < Seff; ++s) {
                const float ms = pp[(ulong)s * (L32_KVL + 2) + L32_KVL];
                if (ms > -FLT_MAX) a += pp[(ulong)s * (L32_KVL + 2) + k] * exp(ms - M);
            }
            ctx[(ulong)th * L32_KVL + k] = a / lsum;
        }
        return;
    }
    // the maximum of the split maxima (any order: exact), the weight of every split once, the denominator in split order (the same sum as the plain version), then the weighted sum of the partials
    float mloc = -FLT_MAX;
    for (int s = int(tid); s < Seff; s += 256) mloc = max(mloc, pp[(ulong)s * (L32_KVL + 2) + L32_KVL]);
    const float M = tg_max(mloc, sm, tid, 256);
    for (int s = int(tid); s < Seff; s += 256) {
        const float ms = pp[(ulong)s * (L32_KVL + 2) + L32_KVL];
        w[s] = ms > -FLT_MAX ? exp(ms - M) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float lsum = 0.0f;
        for (int s = 0; s < Seff; ++s) lsum += pp[(ulong)s * (L32_KVL + 2) + L32_KVL + 1] * w[s];
        lsum_s = lsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lsum = lsum_s;
    for (int r = 0; r < 2; ++r) {
        const int k = int(tid) + r * 256;
        float a = 0.0f;
        for (int s = 0; s < Seff; ++s) a += pp[(ulong)s * (L32_KVL + 2) + k] * w[s];
        ctx[(ulong)th * L32_KVL + k] = a / lsum;
    }
}
// out[t][h][v] = (sum_k ctx[t][h][k] * wv_b[h][v][k]) * sigmoid(gate_logit[t][h]).  grid (N, H), 128 threads
kernel void mla_out(device const float* ctx [[buffer(0)]], device const ushort* wv [[buffer(1)]], device const float* gate [[buffer(2)]], device float* out [[buffer(3)]],
                    uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(gid.x), h = int(gid.y), th = t * L32_H + h;
    threadgroup float cs[L32_KVL];
    for (int k = int(tid); k < L32_KVL; k += 128) cs[k] = ctx[(ulong)th * L32_KVL + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31, w = tid >> 5;
    const float g = sigmoidf_(gate[th]);
    for (int v = int(w); v < L32_VH; v += 4) {
        device const ushort* row = wv + ((ulong)h * L32_VH + v) * L32_KVL;
        float a = 0.0f;
        for (int k = int(lane); k < L32_KVL; k += 32) a += cs[k] * bf16f_(row[k]);
        a = simd_sum(a);
        if (lane == 0) out[(ulong)th * L32_VH + v] = a * g;
    }
}

// ------------------------------------------------------------------------------------------------ ALF-LB router (one simdgroup per token)
kernel void alflb_route(device const float* logits [[buffer(0)]], device const float* sel_bias [[buffer(1)]], device int* out_idx [[buffer(2)]], device float* out_w [[buffer(3)]],
                        uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    constexpr int E = L32_E, per = L32_E / L32_NGROUP, top_n = L32_TOPK;
    threadgroup float sig[E], sc[E];
    threadgroup uchar flag[E];
    threadgroup float gscore[L32_NGROUP];
    threadgroup int gkeep[L32_NGROUP], chosen[L32_TOPK];
    device const float* lg = logits + (ulong)t * E;
    for (int e = int(lane); e < E; e += 32) {
        sig[e] = sigmoidf_(lg[e]);
        sc[e] = sig[e] + sel_bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < L32_NGROUP; ++g) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = int(lane); i < per; i += 32) {
            const float vv = sc[g * per + i];
            if (vv > m1) { m2 = m1; m1 = vv; } else if (vv > m2) m2 = vv;
        }
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float b1 = simd_shuffle_xor(m1, o), b2 = simd_shuffle_xor(m2, o);
            const float n1 = max(m1, b1);
            m2 = max(min(m1, b1), max(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[g] = m1 + m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (int g = 0; g < L32_NGROUP; ++g) gkeep[g] = 0;
        for (int k = 0; k < L32_TOPKG; ++k) {
            int best = -1;
            for (int g = 0; g < L32_NGROUP; ++g)
                if (!gkeep[g] && (best < 0 || gscore[g] > gscore[best])) best = g;
            gkeep[best] = 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < E; e += 32) flag[e] = gkeep[e / per] ? 1 : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int it = 0; it < top_n; ++it) {
        float bv = -FLT_MAX;
        int bi = 0x7FFFFFFF;
        for (int e = int(lane); e < E; e += 32)
            if (flag[e] == 1 && sc[e] > bv) { bv = sc[e]; bi = e; }
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi == 0x7FFFFFFF) bi = 0;
        if (lane == 0) { chosen[it] = bi; flag[bi] = 2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(lane) < top_n) out_idx[(ulong)t * top_n + lane] = chosen[lane];
    float tot = 0.0f;
    for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
    const float kk = L32_SCALE / (tot + 1e-20f);
    if (int(lane) < top_n) out_w[(ulong)t * top_n + lane] = sig[chosen[lane]] * kk;
}

// ------------------------------------------------------------------------------------------------ routed experts (pair p = token * top_k + slot)
struct ExpertDesc { ulong off; int gu_code; int dn_code; int dn_off; int body_bytes; };

template <int CODE>
inline float exp_row_dot(device const uchar* rowp, int nsb, device const float* a, uint lane) {
    float acc[1] = {0.0f};
    row_dot<CODE, 1>(rowp, nsb, a, nsb * 256, 1, 0, lane, acc);
    return acc[0];
}
inline float exp_row_dot_code(int code, device const uchar* rowp, int nsb, device const float* a, uint lane) {
    switch (code) {
        case 4: return exp_row_dot<4>(rowp, nsb, a, lane);
        case 5: return exp_row_dot<5>(rowp, nsb, a, lane);
        case 6: return exp_row_dot<6>(rowp, nsb, a, lane);
        case 2: return exp_row_dot<2>(rowp, nsb, a, lane);
        case 3: return exp_row_dot<3>(rowp, nsb, a, lane);
        default: return exp_row_dot<8>(rowp, nsb, a, lane);
    }
}
inline int sb_bytes_rt(int code) { return code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

// gu[p][r] = W_gu(row r) . x[token] (rows 2I, K = D).  grid (2I/4, P), 128 threads.  sec4 = Section 4 of the file (the descriptors' offsets are relative to it)
kernel void moe_gu(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const int* idx [[buffer(2)]], device const float* x [[buffer(3)]],
                   device float* gu [[buffer(4)]], constant int& layer_base [[buffer(5)]],
                   uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int rows = 2 * L32_I;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const int p = int(gid.y), token = p / L32_TOPK;
    const uint lane = tid & 31;
    const ExpertDesc d = desc[layer_base + idx[p]];
    device const uchar* slab = sec4 + d.off;
    const int nsb = L32_D >> 8;
    device const uchar* rowp = slab + rows + (ulong)row * nsb * sb_bytes_rt(d.gu_code);
    float acc = exp_row_dot_code(d.gu_code, rowp, nsb, x + (ulong)token * L32_D, lane);
    acc = simd_sum(acc);
    if (lane == 0) gu[(ulong)p * rows + row] = acc;
}
// a = swiglu(gu) / S_xd -> FWHT-128.  grid P, (I/128)*32 threads
kernel void moe_act(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const int* idx [[buffer(2)]], device const float* gu [[buffer(3)]],
                    device float* actp [[buffer(4)]], constant int& layer_base [[buffer(5)]], constant float& lim [[buffer(6)]],
                    uint p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    device const half* sxd = (device const half*)(sec4 + desc[layer_base + idx[p]].off);
    device const float* g = gu + (ulong)p * 2 * L32_I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = int(b) * 128 + int(lane) * 4 + i;
        v[i] = swiglu1(g[e], g[L32_I + e], lim) / float(sxd[e]);
    }
    fwht128_simd(v, lane);
    *(device float4*)(actp + (ulong)p * L32_I + b * 128 + lane * 4) = float4(v[0], v[1], v[2], v[3]);
}
// ye[p][r] = W_dn(row r) . act[p] (rows D, K = I).  grid (D/4, P), 128 threads
kernel void moe_dn(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const int* idx [[buffer(2)]], device const float* actp [[buffer(3)]],
                   device float* ye [[buffer(4)]], constant int& layer_base [[buffer(5)]],
                   uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= L32_D) return;
    const int p = int(gid.y);
    const uint lane = tid & 31;
    const ExpertDesc d = desc[layer_base + idx[p]];
    const int nsb = L32_I >> 8;
    device const uchar* rowp = sec4 + d.off + d.dn_off + (ulong)row * nsb * sb_bytes_rt(d.dn_code);
    float acc = exp_row_dot_code(d.dn_code, rowp, nsb, actp + (ulong)p * L32_I, lane);
    acc = simd_sum(acc);
    if (lane == 0) ye[(ulong)p * L32_D + row] = acc;
}
// x[t] = (x[t] + ysh[t]) + sum_k w[t][k] * ye[t * top_k + k], then (has_norm) y[t] = RMSNorm(x[t]) * gamma: the combine and the NEXT layer's input norm in one kernel.  grid N, 256 threads
constexpr constant int NV_ = (L32_D + 255) / 256;
#ifndef COMB_PROBE
#define COMB_PROBE 0   // timing probe (1: no expert sum, 2: no reduction, 4: no output write) of moe_combine_norm / add_rmsnorm: wrong results, decode speed only
#endif
kernel void moe_combine_norm(device float* x [[buffer(0)]], device const float* ye [[buffer(1)]], device const float* w [[buffer(2)]], device const float* ysh [[buffer(3)]],
                             device const float* gamma [[buffer(4)]], device float* y [[buffer(5)]], constant int& has_norm [[buffer(6)]], device const int* posmap [[buffer(7)]], constant int& use_pos [[buffer(8)]],
                             uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float xv[NV_];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
        xv[j] = 0.0f;
        if (d < L32_D) {
            float s = 0.0f;
#if !(COMB_PROBE & 1)
            for (int k = 0; k < L32_TOPK; ++k) s += w[t * L32_TOPK + k] * ye[(ulong)(use_pos ? posmap[t * L32_TOPK + k] : (t * L32_TOPK + k)) * L32_D + d];
#endif
            const ulong at = (ulong)t * L32_D + d;
            const float v = (x[at] + ysh[at]) + s;
            x[at] = v;
            xv[j] = v;
            ss += v * v;
        }
    }
    if (!has_norm) return;
#if !(COMB_PROBE & 2)
    ss = tg_sum(ss, sm, tid, 256);
#endif
    const float r = 1.0f / sqrt(ss / float(L32_D) + L32_EPS);
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
#if !(COMB_PROBE & 4)
        if (d < L32_D) y[(ulong)t * L32_D + d] = xv[j] * r * gamma[d];
#endif
    }
}
// x[t] += dlt[t] (has_d), then y[t] = RMSNorm(x[t]) * gamma.  grid N, 256 threads
kernel void add_rmsnorm(device float* x [[buffer(0)]], device const float* dlt [[buffer(1)]], device const float* gamma [[buffer(2)]], device float* y [[buffer(3)]],
                        constant int& has_d [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float xv[NV_];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
        xv[j] = 0.0f;
        if (d < L32_D) {
            const ulong at = (ulong)t * L32_D + d;
            const float v = has_d ? x[at] + dlt[at] : x[at];
            if (has_d) x[at] = v;
            xv[j] = v;
            ss += v * v;
        }
    }
#if !(COMB_PROBE & 2)
    ss = tg_sum(ss, sm, tid, 256);
#endif
    const float r = 1.0f / sqrt(ss / float(L32_D) + L32_EPS);
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
#if !(COMB_PROBE & 4)
        if (d < L32_D) y[(ulong)t * L32_D + d] = xv[j] * r * gamma[d];
#endif
    }
}

// The same two kernels with 1024 threads per row (4 of the 16 element slots per thread: the latency chain of loads is 4x shorter, the row's threadgroup fills a whole core).  The result is BIT-IDENTICAL to the 256-thread kernels:
// the per-slot values go through threadgroup memory and the first 256 threads sum their 16 slots in the original order, then the same simdgroup / 8-partial reduction.
constexpr constant int NW_ = (NV_ + 3) / 4;   // slots per thread: thread q (0..3) of a column takes the slots q, q + 4, ... below NV_ (L32_D = 2560: NV_ = 10 slots)
inline float rms_tail_w(threadgroup float* xs, threadgroup float* sm, uint tid) {
    if (tid < 256) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < NV_; ++j) { const float v = xs[j * 256 + tid]; ss += v * v; }
        ss = simd_sum(ss);
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < 8; ++i) r += sm[i];
    return 1.0f / sqrt(r / float(L32_D) + L32_EPS);
}
kernel void moe_combine_norm_w(device float* x [[buffer(0)]], device const float* ye [[buffer(1)]], device const float* w [[buffer(2)]], device const float* ysh [[buffer(3)]],
                               device const float* gamma [[buffer(4)]], device float* y [[buffer(5)]], constant int& has_norm [[buffer(6)]], device const int* posmap [[buffer(7)]], constant int& use_pos [[buffer(8)]],
                               uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[NV_ * 256];
    threadgroup float sm[8];
    const int t0 = int(tid) & 255, q = int(tid) >> 8;
    float xv[NW_];
#pragma unroll
    for (int i = 0; i < NW_; ++i) {
        const int j = q + 4 * i;
        if (j >= NV_) break;
        const int d = t0 + j * 256;
        float s = 0.0f;
        for (int k = 0; k < L32_TOPK; ++k) s += w[t * L32_TOPK + k] * ye[(ulong)(use_pos ? posmap[t * L32_TOPK + k] : (t * L32_TOPK + k)) * L32_D + d];
        const ulong at = (ulong)t * L32_D + d;
        const float v = (x[at] + ysh[at]) + s;
        x[at] = v;
        xv[i] = v;
        xs[j * 256 + t0] = v;
    }
    if (!has_norm) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rms_tail_w(xs, sm, tid);
#pragma unroll
    for (int i = 0; i < NW_; ++i) {
        const int j = q + 4 * i;
        if (j >= NV_) break;
        const int d = t0 + j * 256;
        y[(ulong)t * L32_D + d] = xv[i] * r * gamma[d];
    }
}
kernel void add_rmsnorm_w(device float* x [[buffer(0)]], device const float* dlt [[buffer(1)]], device const float* gamma [[buffer(2)]], device float* y [[buffer(3)]],
                          constant int& has_d [[buffer(4)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[NV_ * 256];
    threadgroup float sm[8];
    const int t0 = int(tid) & 255, q = int(tid) >> 8;
    float xv[NW_];
#pragma unroll
    for (int i = 0; i < NW_; ++i) {
        const int j = q + 4 * i;
        if (j >= NV_) break;
        const int d = t0 + j * 256;
        const ulong at = (ulong)t * L32_D + d;
        const float v = has_d ? x[at] + dlt[at] : x[at];
        if (has_d) x[at] = v;
        xv[i] = v;
        xs[j * 256 + t0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rms_tail_w(xs, sm, tid);
#pragma unroll
    for (int i = 0; i < NW_; ++i) {
        const int j = q + 4 * i;
        if (j >= NV_) break;
        const int d = t0 + j * 256;
        y[(ulong)t * L32_D + d] = xv[i] * r * gamma[d];
    }
}

kernel void copy_row_k(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < n) dst[i] = src[i];
}

kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < n) dst[i] = src[i];
}

// pictures (Engine::forward_mm): the rows of x whose flag is set take the picture embedding (fp32 [N][L32_D]) instead of the token embedding.  grid N, 256 threads
kernel void embed_override(device const float* emb [[buffer(0)]], device const uchar* flag [[buffer(1)]], device float* x [[buffer(2)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (flag[t] == 0) return;
    for (int i = int(tid); i < L32_D; i += 256) x[(ulong)t * L32_D + i] = emb[(ulong)t * L32_D + i];
}

// ============================================================================================ Bailing Loop Adapter (LingLoop)
// x[i] += dlt[i].  grid ceil(n / 256), 256 threads
kernel void vec_add(device float* x [[buffer(0)]], device const float* dlt [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < n) x[i] += dlt[i];
}

// Weightless FP32 RMSNorm (eps = 1e-6) over `rows` rows of length L32_D: key_stack = rms_norm(prev_states, 1e-6).  grid rows, 256 threads
kernel void loop_rms_stack(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                           uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    device const float* xr = src + (ulong)r * L32_D;
    device float* yr = dst + (ulong)r * L32_D;
    float ss = 0.0f;
    for (int i = int(tid); i < L32_D; i += 256) ss += xr[i] * xr[i];
    ss = tg_sum(ss, sm, tid, 256);
    const float inv = 1.0f / sqrt(ss / float(L32_D) + 1e-6f);
    for (int i = int(tid); i < L32_D; i += 256) yr[i] = xr[i] * inv;
}

// Depth attention reader: reads previous-pass states [core_len, N, L32_D] with normalized keys [core_len, N, L32_D]
// and queries [2, L32_D] (row 0 = attn, row 1 = ffn).  grid (N, 2), 256 threads
kernel void loop_depth_read(device const float* prev_states [[buffer(0)]], device const float* key_stack [[buffer(1)]],
                            device const float* msg_query [[buffer(2)]], device float* out_attn [[buffer(3)]],
                            device float* out_ffn [[buffer(4)]], constant int& core_len [[buffer(5)]], constant int& N [[buffer(6)]],
                            uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    threadgroup float wts[64];
    const int t = int(gid.x), site = int(gid.y);
    device const float* q = msg_query + (ulong)site * L32_D;
    const float scale = 1.0f / sqrt(float(L32_D));
    for (int s = 0; s < core_len; ++s) {
        device const float* ks = key_stack + ((ulong)s * N + t) * L32_D;
        float dot = 0.0f;
        for (int i = int(tid); i < L32_D; i += 256) dot += ks[i] * q[i];
        dot = tg_sum(dot, sm, tid, 256);
        if (tid == 0) wts[s] = dot * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = wts[0];
        for (int s = 1; s < core_len; ++s) mx = max(mx, wts[s]);
        float sum = 0.0f;
        for (int s = 0; s < core_len; ++s) { wts[s] = exp(wts[s] - mx); sum += wts[s]; }
        const float inv = 1.0f / sum;
        for (int s = 0; s < core_len; ++s) wts[s] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* dst = (site == 0 ? out_attn : out_ffn) + (ulong)t * L32_D;
    for (int i = int(tid); i < L32_D; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < core_len; ++s) acc += wts[s] * prev_states[((ulong)s * N + t) * L32_D + i];
        dst[i] = acc;
    }
}

// Cross-pass gate input: cat[t] = [rms_norm(x[t], 1e-6), rms_norm(msg[t], 1e-6)] of shape [N, 2 * L32_D].  grid (N, 2), 256 threads
kernel void loop_gate_prep(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device float* cat [[buffer(2)]],
                           uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    const int t = int(gid.x), which = int(gid.y);
    device const float* xr = (which == 0 ? x : msg) + (ulong)t * L32_D;
    device float* yr = cat + (ulong)t * (2 * L32_D) + (ulong)which * L32_D;
    float ss = 0.0f;
    for (int i = int(tid); i < L32_D; i += 256) ss += xr[i] * xr[i];
    ss = tg_sum(ss, sm, tid, 256);
    const float inv = 1.0f / sqrt(ss / float(L32_D) + 1e-6f);
    for (int i = int(tid); i < L32_D; i += 256) yr[i] = xr[i] * inv;
}

// Cross-pass gate output: out[i] = x[i] - tanh(forget[i]) * x[i] + tanh(gain[i]) * msg[i].  grid ceil(n / 256), 256 threads
kernel void loop_gate_apply(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]],
                            device const float* gain_pre [[buffer(2)]], device const float* forget_pre [[buffer(3)]],
                            device float* out [[buffer(4)]], constant int& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    const float xv = x[i];
    const float g = tanh(gain_pre[i]);
    const float f = tanh(forget_pre[i]);
    out[i] = (xv - f * xv) + g * msg[i];
}
