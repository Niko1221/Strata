#include <metal_stdlib>
using namespace metal;

constant uint DF_HD = 128;
constant uint DF_TOPK = 32;

inline float df_bf16(ushort h) { return as_type<float>(uint(h) << 16); }

kernel void nc_df_pick(device const float4* st [[buffer(0)]], device float4* out [[buffer(1)]], constant uint& H4 [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    out[ulong(g.y) * H4 + g.x] = st[ulong(g.y) * 3ul * H4 + g.x];
}

struct DfMulP { uint rows, K, T, acc; };
constant uint DF_BK = 128, DF_BR = 64;
constant uint DF_TILE = DF_BR * 2 + DF_BR * DF_BK;
constant uint DF_STEP = 64;
template <uint BT, uint KS>
kernel void nc_df_mul(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
                      constant DfMulP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NT = 512 / KS, NA = BT * DF_STEP / 4, NB = DF_STEP * DF_BR / 4;
    threadgroup half4 As[KS * NA], Bs[KS * NB];
    threadgroup float Cs[KS * BT * DF_BR];
    const uint part = tid / NT, lt = tid % NT, s0 = sg % (16 / KS), row8 = s0 % 8, tok8 = s0 / 8;
    const uint t0 = tg.y * BT, nt = min(BT, p.T - t0), nb = p.K / DF_BK, k0 = part * nb / KS, k1 = (part + 1) * nb / KS;
    threadgroup half4* A = As + part * NA;
    threadgroup half4* B = Bs + part * NB;
    device const uchar* tile = W + (ulong(tg.x) * nb + k0) * DF_TILE;
    simdgroup_float8x8 c = simdgroup_float8x8(0.0f);
    for (uint i = 0; i < (nb + KS - 1) / KS; ++i, tile += DF_TILE) {
        const bool on = k0 + i < k1;
        device const half4* sc = (device const half4*)tile;
        for (uint s = 0; s < DF_BK; s += DF_STEP) {
            device const char4* q = (device const char4*)(tile + DF_BR * 2 + s * DF_BR);
            if (on) {
                for (uint v = lt; v < NB; v += NT) B[v] = half4(q[v]) * sc[v % (DF_BR / 4)];
                for (uint v = lt; v < NA; v += NT) {
                    const uint t = v / (DF_STEP / 4), k = (k0 + i) * DF_BK + s + v % (DF_STEP / 4) * 4;
                    A[v] = t < nt ? half4(*(device const float4*)(x + ulong(t0 + t) * p.K + k)) : half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (on) for (uint k = 0; k < DF_STEP; k += 8) {
                simdgroup_half8x8 a, b;
                simdgroup_load(b, (threadgroup half*)B + k * DF_BR + row8 * 8, DF_BR);
                simdgroup_load(a, (threadgroup half*)A + tok8 * 8 * DF_STEP + k, DF_STEP);
                simdgroup_multiply_accumulate(c, a, b, c);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(c, Cs + part * BT * DF_BR + tok8 * 8 * DF_BR + row8 * 8, DF_BR);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = tid; v < nt * DF_BR; v += 512) {
        float r = 0.0f;
        for (uint k = 0; k < KS; ++k) r += Cs[k * BT * DF_BR + v];
        device float* o = y + ulong(t0 + v / DF_BR) * p.rows + tg.x * DF_BR + v % DF_BR;
        *o = r / 128.0f + (p.acc ? *o : 0.0f);
    }
}
template [[host_name("nc_df_mul_16")]] kernel void nc_df_mul<16, 1>(device const uchar*, device const float*, device float*, constant DfMulP&, uint2, uint, uint);
template [[host_name("nc_df_mul_8")]] kernel void nc_df_mul<8, 2>(device const uchar*, device const float*, device float*, constant DfMulP&, uint2, uint, uint);

struct DfConvP { uint H, groups, taps, side, add; };
kernel void nc_df_conv(device const float* x [[buffer(0)]], device const float* dyn [[buffer(1)]], device const float* base [[buffer(2)]],
                       device float* y [[buffer(3)]], constant DfConvP& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint r = g.y, c = g.x * 4u, grp = c / (p.H / p.groups);
    device const float* d = dyn + ulong(r) * 2u * p.taps * p.groups + p.side * p.taps * p.groups;
    float4 v = float4(0.0f);
    for (uint t = 0; t < p.taps && t <= r; ++t) {
        const float4 k = *(device const float4*)(base + (p.side * p.taps + t) * p.H + c) + d[t * p.groups + grp];
        v += k * *(device const float4*)(x + ulong(r - t) * p.H + c);
    }
    device float4* o = (device float4*)(y + ulong(r) * p.H + c);
    *o = p.add ? *o + v : v;
}

struct DfPrepP { uint heads, pos0, ring, rope; float eps, theta; };
inline float4 df_head(device const float* x, device const float* w, float eps, float theta, uint pos, bool rope, uint lane) {
    const float4 a = *(device const float4*)(x + lane * 4u);
    const float r = rsqrt(simd_sum(dot(a, a)) / float(DF_HD) + eps);
    const float4 v = a * r * *(device const float4*)(w + lane * 4u);
    if (!rope) return v;
    const float4 o = simd_shuffle(v, ushort(lane ^ 16u));
    const float4 i = float4(uint4(lane & 15u) * 4u + uint4(0, 1, 2, 3));
    const float4 ang = float(pos) * precise::exp(-i / 64.0f * precise::log(theta));
    const float4 cs = precise::cos(ang), sn = precise::sin(ang);
    return lane < 16u ? v * cs - o * sn : v * cs + o * sn;
}
kernel void nc_df_q(device const float* q [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
                    constant DfPrepP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong o = (ulong(tg.y) * p.heads + tg.x) * DF_HD;
    *(device float4*)(out + o + lane * 4u) = df_head(q + o, w, p.eps, p.theta, p.pos0 + tg.y, p.rope != 0u, lane);
}
kernel void nc_df_kv(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]], device const float* w [[buffer(2)]],
                     device half* kr [[buffer(3)]], device half* vr [[buffer(4)]], constant DfPrepP& p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong o = (ulong(tg.y) * p.heads + tg.x) * DF_HD;
    const uint pos = p.pos0 + tg.y;
    const ulong s = (ulong(pos % p.ring) * p.heads + tg.x) * DF_HD + lane * 4u;
    *(device half4*)(kr + s) = half4(df_head(k + o, w, p.eps, p.theta, pos, p.rope != 0u, lane));
    *(device half4*)(vr + s) = half4(*(device const float4*)(v + o + lane * 4u));
}

struct DfAttnP { uint rows, heads, kv_heads, anchor, lo, hi, ring, span, nsplit; };
kernel void nc_df_attn_part(device const float* q [[buffer(0)]], device const half* kr [[buffer(1)]], device const half* vr [[buffer(2)]],
                            device float* acc_o [[buffer(3)]], device float* ml_o [[buffer(4)]], constant DfAttnP& p [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 32u;
    threadgroup half4 K[BK * DF_HD / 4u], V[BK * DF_HD / 4u];
    const uint per = p.heads / p.kv_heads, nt = per * 128u, row = tg.y * 4u + sg / per, head = tg.x * per + sg % per;
    const uint nkeys = p.hi - p.lo, a = tg.z * nkeys / p.nsplit, b = (tg.z + 1u) * nkeys / p.nsplit;
    const float4 qv = row < p.rows ? *(device const float4*)(q + (ulong(row) * p.heads + head) * DF_HD + lane * 4u) * rsqrt(float(DF_HD)) : float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint k0 = a; k0 < b; k0 += BK) {
        const uint cnt = min(BK, b - k0);
        for (uint i = tid; i < cnt * DF_HD / 4u; i += nt) {
            const ulong s = (ulong((p.lo + k0 + i / 32u) % p.ring) * p.kv_heads + tg.x) * DF_HD + (i % 32u) * 4u;
            K[i] = *(device const half4*)(kr + s);
            V[i] = *(device const half4*)(vr + s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < cnt; ++r) {
            const uint key = p.lo + k0 + r;
            const float d = simd_sum(dot(qv, float4(K[r * 32u + lane])));
            if (key < p.anchor && p.anchor + row - key >= p.span) continue;
            const float mn = max(m, d), c = m == -INFINITY ? 0.0f : exp(m - mn), w = exp(d - mn);
            l = l * c + w;
            acc = acc * c + w * float4(V[r * 32u + lane]);
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row >= p.rows) return;
    const ulong o = (ulong(row) * p.heads + head) * p.nsplit + tg.z;
    *(device float4*)(acc_o + o * DF_HD + lane * 4u) = acc;
    if (lane == 0u) { ml_o[o * 2u] = m; ml_o[o * 2u + 1u] = l; }
}
kernel void nc_df_attn_merge(device const float* acc_i [[buffer(0)]], device const float* ml [[buffer(1)]], device float* out [[buffer(2)]],
                             constant DfAttnP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong h = ulong(tg.y) * p.heads + tg.x, o = h * p.nsplit;
    float M = -INFINITY, L = 0.0f;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, ml[(o + s) * 2u]);
    float4 v = float4(0.0f);
    for (uint s = 0; s < p.nsplit; ++s) {
        if (ml[(o + s) * 2u] == -INFINITY) continue;
        const float w = exp(ml[(o + s) * 2u] - M);
        L += w * ml[(o + s) * 2u + 1u];
        v += w * *(device const float4*)(acc_i + (o + s) * DF_HD + lane * 4u);
    }
    *(device float4*)(out + h * DF_HD + lane * 4u) = v / L;
}

kernel void nc_df_swiglu(device const float4* g [[buffer(0)]], device const float4* u [[buffer(1)]], device float4* y [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    y[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}

struct DfTopP { uint n, chunk, stage; };
kernel void nc_df_topk(device const float* in [[buffer(0)]], device const int* in_id [[buffer(1)]], device float* val [[buffer(2)]],
                       device int* id [[buffer(3)]], constant DfTopP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    threadgroup uint won;
    const uint c0 = tg.x * p.chunk, n = min(p.chunk, p.n - c0);
    float v[8];
    for (uint j = 0; j < 8u; ++j) {
        const uint i = tid + j * 256u;
        v[j] = i < n ? in[ulong(tg.y) * p.n + c0 + i] : -INFINITY;
    }
    const ulong o = p.stage ? ulong(tg.y) * DF_TOPK : (ulong(tg.y) * ((p.n + p.chunk - 1u) / p.chunk) + tg.x) * DF_TOPK;
    for (uint k = 0; k < DF_TOPK; ++k) {
        uint jb = 0;
        for (uint j = 1; j < 8u; ++j) if (v[j] > v[jb]) jb = j;
        const float sm = simd_max(v[jb]);
        const uint who = simd_min(v[jb] == sm ? tid + jb * 256u : 0xFFFFu);
        if (lane == 0u) { bv[sg] = sm; bi[sg] = who; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint s = 0;
            for (uint i = 1; i < 8u; ++i) if (bv[i] > bv[s]) s = i;
            won = bi[s];
            const bool ok = bv[s] != -INFINITY;
            val[o + k] = bv[s];
            id[o + k] = ok ? (p.stage ? in_id[ulong(tg.y) * p.n + won] : int(c0 + won)) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (won % 256u == tid) v[won / 256u] = -INFINITY;
    }
}

struct DfWalkP { uint k, rank; };
kernel void nc_df_walk(device const float* val [[buffer(0)]], device const int* id [[buffer(1)]], device const float* h [[buffer(2)]],
                       device const ushort* A [[buffer(3)]], device const ushort* B [[buffer(4)]], device int* ids [[buffer(5)]],
                       device float* prob [[buffer(6)]], constant DfWalkP& p [[buffer(7)]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ah[256], sc[DF_TOPK];
    threadgroup int prev;
    if (tid == 0u) prev = ids[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < p.k; ++s) {
        if (tid < p.rank) ah[tid] = df_bf16(A[ulong(prev) * p.rank + tid]) * h[ulong(s) * p.rank + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int c = id[s * DF_TOPK + sg];
        float d = 0.0f;
        if (c >= 0) for (uint j = lane; j < p.rank; j += 32u) d += ah[j] * df_bf16(B[ulong(c) * p.rank + j]);
        d = simd_sum(d);
        if (lane == 0u) sc[sg] = c >= 0 ? val[s * DF_TOPK + sg] + d : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint b = 0;
            for (uint i = 1; i < DF_TOPK; ++i) if (sc[i] > sc[b]) b = i;
            float z = 0.0f;
            for (uint i = 0; i < DF_TOPK; ++i) z += exp(sc[i] - sc[b]);
            prob[s] = 1.0f / z;
            prev = id[s * DF_TOPK + b];
            ids[s + 1u] = prev;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
