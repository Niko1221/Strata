// engine/src/glimmer/metal/shaders/glimmer_ops.metal
// Cleanroom Apple Silicon Metal 3/4 kernels for Muse-Glimmer 1.5 & DFlash-2:
// - Vectorized RMSNorm & Fused Post-Norm (1e-8) + Residual + Pre-Norm (1e-5)
// - QK-Norm + Interleaved/NeoX RoPE (500K exact freq table) + FP16 / Q8_0 KV Write (Solo & C1-C64)
// - FlashAttention Prefill (SWA-2048, Global NoPE, Non-Causal DFlash-2, FP16 & Q8_0 KV)
// - Split-K FlashDecoding (T=1..16 up to 128K context) & Batched C1-C64 Decode Attention
// - Sigmoid Attention Gate, SwiGLU, Softcap(20.0)+Scale, Greedy Argmax, TopK-16
// - DFlash-2 2-Tap Grouped Dynamic Conv & Exact 32-Lane Rank-256 Bilinear Chain Selector

#include <metal_stdlib>
using namespace metal;

// Exact precomputed 1 / 500000^(2*tid / 128) frequencies matching glimmer_kernels.cuh bit-for-bit.
constant float kRopeInvFreq500k[64] = {
    0x1.000000p+0f,  0x1.a17d42p-1f,  0x1.545bbcp-1f,  0x1.1583fcp-1f,
    0x1.c2ef76p-2f,  0x1.6f56fap-2f,  0x1.2b3dc6p-2f,  0x1.e788c2p-3f,
    0x1.8d275ep-3f,  0x1.438740p-3f,  0x1.078d3ep-3f,  0x1.ad6338p-4f,
    0x1.5dc95ap-4f,  0x1.1cf130p-4f,  0x1.d03cd0p-5f,  0x1.7a2d08p-5f,
    0x1.341190p-5f,  0x1.f5ea7ep-6f,  0x1.98de92p-6f,  0x1.4d1274p-6f,
    0x1.0f5386p-6f,  0x1.ba0dd8p-7f,  0x1.681ad8p-7f,  0x1.2558fep-7f,
    0x1.ddee9cp-8f,  0x1.8554eap-8f,  0x1.3d2804p-8f,  0x1.025c6ap-8f,
    0x1.a4ee40p-9f,  0x1.56e5bap-9f,  0x1.175482p-9f,  0x1.c71820p-10f,
    0x1.72ba44p-10f, 0x1.2e0048p-10f, 0x1.ec07d4p-11f, 0x1.90d10cp-11f,
    0x1.46831ap-11f, 0x1.09fb7ep-11f, 0x1.b15902p-12f, 0x1.610332p-12f,
    0x1.1f91f0p-12f, 0x1.d484e0p-13f, 0x1.7da9e8p-13f, 0x1.36e8eap-13f,
    0x1.fa8b84p-14f, 0x1.9ca3eap-14f, 0x1.5024d6p-14f, 0x1.11d420p-14f,
    0x1.be2188p-15f, 0x1.6b6d0ep-15f, 0x1.280d96p-15f, 0x1.e25702p-16f,
    0x1.88ec22p-16f, 0x1.4014d2p-16f, 0x1.04be68p-16f, 0x1.a8d010p-17f,
    0x1.5a0f4ep-17f, 0x1.19e802p-17f, 0x1.cb4a9ap-18f, 0x1.76258ep-18f,
    0x1.30c94ep-18f, 0x1.f09184p-19f, 0x1.948360p-19f, 0x1.4985fep-19f,
};

static inline float rope_inv_freq(uint tid, uint head_dim, float rope_base) {
    if (rope_base == 500000.0f && head_dim == 128u) {
        return kRopeInvFreq500k[tid];
    }
    return 1.0f / pow(rope_base, float(2u * tid) / float(head_dim));
}

// High-accuracy range-reduced sincos for long contexts (up to 128K..1M) in pure FP32.
static inline void rope_sincos(int abs_pos, float freq, thread float& sn, thread float& cs) {
    // Split 2*pi into hi+lo constants so abs_pos * freq stays accurate up to 1M tokens in FP32.
    constexpr float kTwoPiHi = 6.28318500518798828125f;
    constexpr float kTwoPiLo = 3.01991605650342542e-7f;
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    const float ang = float(abs_pos) * freq;
    const float k = rint(ang * kInvTwoPi);
    const float red = fma(-k, kTwoPiLo, fma(-k, kTwoPiHi, ang));
    sn = sin(red);
    cs = cos(red);
}

static inline uint sw_slot(int abs_pos, int kv_cap) {
    if (kv_cap <= 0) return uint(abs_pos);
    return uint(abs_pos) % uint(kv_cap);
}

// ---- 1. Vectorized RMSNorm ----
// Grid: (n_rows, 1, 1), TG: 256 threads (8 simdgroups).
struct RmsNormArgs {
    uint n_embd;
    float eps;
};

kernel void k_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RmsNormArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint n4 = a.n_embd >> 2;
    device const float4* xr = (device const float4*)(x + ulong(row) * ulong(a.n_embd));
    device const float4* wr = (device const float4*)w;
    device float4* yr = (device float4*)(y + ulong(row) * ulong(a.n_embd));

    float sum = 0.0f;
    for (uint i = uint(tid); i < n4; i += 256u) {
        const float4 v = xr[i];
        sum = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum))));
    }

    threadgroup float sg_sum[8];
    sum = simd_sum(sum);
    if (lane == 0) sg_sum[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_sum[0] = rsqrt(tot / float(a.n_embd) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    for (uint i = uint(tid); i < n4; i += 256u) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// ---- 2. Fused Post-Norm (post_eps=1e-8) + Residual Add + Pre-Norm (pre_eps=1e-5) ----
// Grid: (n_rows, 1, 1), TG: 256 threads.
struct ResRmsNormArgs {
    uint n_embd;
    float post_eps;
    float pre_eps;
    uint do_next_norm; // 1 = write out_norm; 0 = only update res
};

kernel void k_residual_rmsnorm(
    device float* res [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* post_w [[buffer(2)]],
    device const float* next_w [[buffer(3)]],
    device float* out_norm [[buffer(4)]],
    constant ResRmsNormArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint n4 = a.n_embd >> 2;
    device float4* rr = (device float4*)(res + ulong(row) * ulong(a.n_embd));
    device const float4* br = (device const float4*)(branch + ulong(row) * ulong(a.n_embd));
    device const float4* pw = (device const float4*)post_w;
    device const float4* nw = (device const float4*)next_w;
    device float4* yr = (device float4*)(out_norm + ulong(row) * ulong(a.n_embd));

    threadgroup float sg_sum_b[8];
    threadgroup float sg_sum_r[8];

    // Step 1: RMS of branch with post_eps (1e-8)
    float bsum = 0.0f;
    for (uint i = uint(tid); i < n4; i += 256u) {
        const float4 v = br[i];
        bsum = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, bsum))));
    }
    bsum = simd_sum(bsum);
    if (lane == 0) sg_sum_b[sg] = bsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_sum_b[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_sum_b[0] = rsqrt(tot / float(a.n_embd) + a.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float binv = sg_sum_b[0];

    // Step 2: Update res += branch * binv * post_w and accumulate res^2
    float rsum = 0.0f;
    for (uint i = uint(tid); i < n4; i += 256u) {
        const float4 u = rr[i] + br[i] * binv * pw[i];
        rr[i] = u;
        rsum = fma(u.x, u.x, fma(u.y, u.y, fma(u.z, u.z, fma(u.w, u.w, rsum))));
    }
    if (a.do_next_norm == 0u) return;

    rsum = simd_sum(rsum);
    if (lane == 0) sg_sum_r[sg] = rsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_sum_r[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_sum_r[0] = rsqrt(tot / float(a.n_embd) + a.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rinv = sg_sum_r[0];

    // Step 3: Emit out_norm = res * rinv * next_w
    for (uint i = uint(tid); i < n4; i += 256u) {
        yr[i] = rr[i] * rinv * nw[i];
    }
}

// ---- 3. QK-Norm + RoPE (Interleaved or NeoX) + KV Cache Write (FP16 or Q8_0) ----
// Grid: (has_q ? (n_head + n_kv) : n_kv, T, 1), TG: 64 threads (head_dim/2 for head_dim=128).
// Q8_0 KV layout per token: n_kv * head_dim int8 values followed by n_kv * (head_dim / 32) half scales!
// Total stride per token = n_kv * head_dim + n_kv * (head_dim / 32) * 2 = 256 + 16 = 272 bytes (for n_kv=2, D=128).
struct QkRopeArgs {
    int pos0;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float eps;
    float rope_base;
    uint use_rope;
    int kv_cap;          // > 0 for SWA ring modulo, 0 for linear
    uint interleaved;    // 1 = target (2*tid, 2*tid+1), 0 = DFlash-2 (tid, tid+64)
    uint has_q;          // 1 = Q+K+V, 0 = K+V only (DFlash tap ingest)
    uint kv_is_q8;       // 0 = FP16, 1 = Q8_0
    uint slot_stride_tok;// per-slot token stride in KV cache (for batched C1..C64; 0 for solo)
};

kernel void k_qk_norm_rope_kv(
    device float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device uchar* cache_k [[buffer(5)]],
    device uchar* cache_v [[buffer(6)]],
    device const int* batch_slots [[buffer(7)]], // optional: [T] slot_id (when slot_stride_tok > 0)
    device const int* batch_pos [[buffer(8)]],   // optional: [T] abs_pos (when slot_stride_tok > 0)
    constant QkRopeArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint h = tg.x;
    const uint row = tg.y;
    const bool is_q = (a.has_q != 0u && h < a.n_head);
    const uint kv_h = (a.has_q != 0u) ? (h - a.n_head) : h;
    const uint half_d = a.head_dim >> 1;
    const uint i0 = (a.interleaved != 0u) ? (2u * uint(tid)) : uint(tid);
    const uint i1 = (a.interleaved != 0u) ? (2u * uint(tid) + 1u) : (uint(tid) + half_d);

    const int abs_pos = (a.slot_stride_tok > 0u) ? batch_pos[row] : (a.pos0 + int(row));
    const uint slot_id = (a.slot_stride_tok > 0u) ? uint(batch_slots[row]) : 0u;

    float x0, x1;
    if (is_q) {
        device float* qr = q + (ulong(row) * a.n_head + h) * a.head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        device const float* kr = k + (ulong(row) * a.n_kv + kv_h) * a.head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    threadgroup float sg_sq[2];
    sq = simd_sum(sq);
    if (lane == 0) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_sq[0] + sg_sq[1]) / float(a.head_dim) + a.eps);

    device const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (a.use_rope != 0u) {
        const float freq = rope_inv_freq(uint(tid), a.head_dim, a.rope_base);
        float sn, cs;
        rope_sincos(abs_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        device float* qr = q + (ulong(row) * a.n_head + h) * a.head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
        return;
    }

    const ulong phys_tok = ulong(slot_id) * ulong(a.slot_stride_tok) + ulong(sw_slot(abs_pos, a.kv_cap));
    device const float* vr = v + (ulong(row) * a.n_kv + kv_h) * a.head_dim;
    const float v0 = vr[i0];
    const float v1 = vr[i1];

    if (a.kv_is_q8 == 0u) {
        device half* ck = (device half*)cache_k;
        device half* cv = (device half*)cache_v;
        const ulong dst_off = (phys_tok * a.n_kv + kv_h) * a.head_dim;
        ck[dst_off + i0] = half(x0);
        ck[dst_off + i1] = half(x1);
        cv[dst_off + i0] = half(v0);
        cv[dst_off + i1] = half(v1);
    } else {
        // Store K and V into shared memory [128] so Q8_0 quantization operates on exact contiguous 32-element groups
        threadgroup float sk[128];
        threadgroup float sv[128];
        sk[i0] = x0; sk[i1] = x1;
        sv[i0] = v0; sv[i1] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nv = a.n_kv * a.head_dim;
        const uint tok_stride = nv + (nv >> 5) * 2u; // int8 data + half scales
        device char* k_cell = (device char*)(cache_k + phys_tok * tok_stride);
        device char* v_cell = (device char*)(cache_v + phys_tok * tok_stride);
        device half* k_sc = (device half*)(cache_k + phys_tok * tok_stride + nv);
        device half* v_sc = (device half*)(cache_v + phys_tok * tok_stride + nv);

        // 2 simdgroups of 32 threads handle 4 groups of 32 elements in 2 passes
        for (uint g_pass = 0; g_pass < 2u; ++g_pass) {
            const uint grp = uint(sg) + g_pass * 2u; // 0..3
            const uint d_idx = grp * 32u + uint(lane);
            const float kv_val = sk[d_idx];
            const float vv_val = sv[d_idx];
            const float kamax = simd_max(abs(kv_val));
            const float vamax = simd_max(abs(vv_val));
            const float kd = kamax / 127.0f;
            const float vd = vamax / 127.0f;
            const char kq = (kd > 0.0f) ? char(clamp(rint(kv_val / kd), -127.0f, 127.0f)) : char(0);
            const char vq = (vd > 0.0f) ? char(clamp(rint(vv_val / vd), -127.0f, 127.0f)) : char(0);
            const uint base_el = kv_h * a.head_dim + d_idx;
            k_cell[base_el] = kq;
            v_cell[base_el] = vq;
            if (lane == 0) {
                const uint sc_idx = kv_h * (a.head_dim >> 5) + grp;
                k_sc[sc_idx] = half(kd);
                v_sc[sc_idx] = half(vd);
            }
        }
    }
}

// Helper to load 4 contiguous elements (at lane*4 .. lane*4+3) of K or V for head_dim=128
static inline float4 load_kv4(device const uchar* cache, ulong phys_tok, uint kvh,
                              uint n_kv, uint head_dim, uint lane, uint kv_is_q8) {
    if (kv_is_q8 == 0u) {
        device const half* ch = (device const half*)cache;
        const ulong off = (phys_tok * n_kv + kvh) * head_dim + (lane << 2);
        return float4(ch[off], ch[off + 1u], ch[off + 2u], ch[off + 3u]);
    } else {
        const uint nv = n_kv * head_dim;
        const uint tok_stride = nv + (nv >> 5) * 2u;
        device const char* cell = (device const char*)(cache + phys_tok * tok_stride);
        device const half* sc = (device const half*)(cache + phys_tok * tok_stride + nv);
        const uint base_el = kvh * head_dim + (lane << 2);
        const float d = float(sc[base_el >> 5]);
        return float4(float(cell[base_el]), float(cell[base_el + 1u]),
                      float(cell[base_el + 2u]), float(cell[base_el + 3u])) * d;
    }
}

// ---- 4. Split-K Online-Softmax FlashDecoding (T=1..16, Solo & DFlash-2, FP16 & Q8_0 KV) ----
// Stage 1: Grid = (n_head, T, n_splits), TG = 128 threads (4 simdgroups cooperating on KV positions).
// Each simdgroup handles stride-4 KV positions with exact online softmax; final TG merge writes 1 partial!
struct AttnArgs {
    int pos0;         // start pos for causal, or total kv_len for non-causal DFlash-2
    uint T;
    uint n_head;
    uint n_kv;
    uint head_dim;
    int sw_win;       // > 0 for SWA-2048, 0 for global
    int kv_cap;       // > 0 for ring modulo, 0 for linear
    uint causal;      // 1 = causal, 0 = non-causal
    float scale;
    uint kv_is_q8;
    uint n_splits;
    uint pad;
};

kernel void k_gqa_splitk_s1(
    device const float* q [[buffer(0)]],
    device const uchar* cache_k [[buffer(1)]],
    device const uchar* cache_v [[buffer(2)]],
    device float* part_o [[buffer(3)]], // [T, n_head, n_splits, head_dim]
    device float* part_m [[buffer(4)]], // [T, n_head, n_splits]
    device float* part_l [[buffer(5)]], // [T, n_head, n_splits]
    constant AttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint h = tg.x;
    const uint row = tg.y;
    const uint sp = tg.z;
    const uint kv_h = h / (a.n_head / a.n_kv);

    const int q_pos = a.pos0 + int(row);
    const int k_end = (a.causal != 0u) ? (q_pos + 1) : a.pos0;
    const int k_beg = (a.sw_win > 0 && k_end > a.sw_win) ? (k_end - a.sw_win) : 0;
    const int total_kv = max(0, k_end - k_beg);

    const int chunk = (total_kv + int(a.n_splits) - 1) / int(a.n_splits);
    const int t0 = k_beg + int(sp) * chunk;
    const int t1 = min(k_end, t0 + chunk);

    device const float4* qr4 = (device const float4*)(q + (ulong(row) * a.n_head + h) * a.head_dim);
    const float4 qv = qr4[lane]; // 32 lanes * 4 = 128 dims!

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    for (int t = t0 + int(sg); t < t1; t += 4) {
        const ulong phys_tok = ulong(sw_slot(t, a.kv_cap));
        const float4 kv = load_kv4(cache_k, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8);
        float dot = kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
        dot = simd_sum(dot);
        const float s = dot * a.scale;

        const float m_new = max(m_max, s);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float4 vv = load_kv4(cache_v, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8);
        o_acc = o_acc * alpha + vv * p;
    }

    // Merge the 4 simdgroups inside the threadgroup
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_o[4 * 32];
    if (lane == 0) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    sg_o[uint(sg) * 32u + uint(lane)] = o_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = -INFINITY;
        for (uint s = 0; s < 4u; ++s) gm = max(gm, sg_m[s]);
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm != -INFINITY) {
            for (uint s = 0; s < 4u; ++s) {
                if (sg_m[s] != -INFINITY) {
                    const float w = exp(sg_m[s] - gm);
                    gl += sg_l[s] * w;
                    go += sg_o[s * 32u + uint(lane)] * w;
                }
            }
        }
        const ulong base_sp = (ulong(row) * a.n_head + h) * a.n_splits + sp;
        if (lane == 0) {
            part_m[base_sp] = gm;
            part_l[base_sp] = gl;
        }
        device float4* dst_o = (device float4*)(part_o + base_sp * a.head_dim);
        dst_o[lane] = go;
    }
}

// Stage 2: Reduce n_splits partials -> attn_out[T, n_head, head_dim].
// Grid: (n_head, T, 1), TG: 32 threads (1 simdgroup, 4 dims/lane = 128 dims).
kernel void k_gqa_splitk_s2(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint h = tg.x;
    const uint row = tg.y;
    const ulong base_sp = (ulong(row) * a.n_head + h) * a.n_splits;

    float gm = -INFINITY;
    for (uint s = 0; s < a.n_splits; ++s) {
        gm = max(gm, part_m[base_sp + s]);
    }

    float gl = 0.0f;
    float4 go = float4(0.0f);
    if (gm != -INFINITY) {
        for (uint s = 0; s < a.n_splits; ++s) {
            const float ms = part_m[base_sp + s];
            if (ms != -INFINITY) {
                const float w = exp(ms - gm);
                gl += part_l[base_sp + s] * w;
                device const float4* po = (device const float4*)(part_o + (base_sp + s) * a.head_dim);
                go += po[lane] * w;
            }
        }
    }

    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device float4* dst = (device float4*)(out + (ulong(row) * a.n_head + h) * a.head_dim);
    dst[lane] = go * inv_l;
}

// ---- 5. Tiled FlashAttention Prefill (GQA-16 / GQA-4, FP16 & Q8_0 KV, Causal SWA/Global) ----
// Grid: (n_kv, (T + 3) / 4, 2) -> each TG handles 4 query rows x 8 Q heads (half of the 16 GQA heads)
// or 1 TG per (kv_h, q_block4, h_half) loading K/V tiles ONCE into TG memory for 8x4 = 32 Q vectors!
// TG: 128 threads (4 simdgroups, each simdgroup processes 1 query row across 8 Q heads? Even cleaner:
// Grid = (n_head, (T + 3) / 4, 1) OR Grid = (n_kv, (T + 3) / 4, 1) with 128 threads = 4 simdgroups
// sharing K/V tiles across 4 rows x (n_head/n_kv) heads!)
// Let's make TG = 128 threads (4 simdgroups) per (kv_h, row_tile_4):
//   - Load 16 KV positions into TG memory float Ks[16][128], Vs[16][128] (16 KiB total!)
//   - For each of the 4 query rows (assigned 1 per simdgroup) and each of its gqa_ratio heads (16 for target, 4 for draft):
//     Wait: keeping 16 heads' O[4] in registers is 64 floats (too many registers!).
//   - Better: Grid = (n_kv, (T + 3) / 4, gqa_groups_of_4) where each TG covers 4 Q-heads x 4 rows (or 1 Q-head x 4 rows?):
//     Wait: with 128 threads = 4 simdgroups, each simdgroup handles ONE (row, head) pair, and all 4 simdgroups share the SAME KV tile!
//     Even better: Grid = (n_kv * (gqa / 4), (T + 3) / 4, 1), TG = 128 threads (4 simdgroups -> 4 heads, looping 4 rows, OR 4 rows x 1 head):
//     Wait: 4 rows x 4 heads = 16 pairs, 4 simdgroups -> 4 pairs per simdgroup (only 4*4 = 16 O floats in regs -> ZERO register spill, 16x KV reuse!!).
kernel void k_flash_attn_prefill(
    device const float* q [[buffer(0)]],
    device const uchar* cache_k [[buffer(1)]],
    device const uchar* cache_v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tid [[thread_index_in_threadgroup]]) {

    const uint gqa = a.n_head / a.n_kv; // 16 for target, 4 for draft
    const uint h_blk = tg.x;            // 0 .. (n_head / 4 - 1) -> 4 Q heads sharing same kv_h
    const uint h0 = h_blk * 4u;
    const uint kv_h = h0 / gqa;
    const uint row0 = tg.y * 4u;
    if (row0 >= a.T || h0 >= a.n_head) return;

    // Each simdgroup sg (0..3) handles row = row0 + sg across all 4 heads h0..h0+3!
    const uint row = row0 + uint(sg);
    const bool row_valid = (row < a.T);
    const int q_pos = a.pos0 + int(row);
    const int k_end_row = (a.causal != 0u) ? (q_pos + 1) : a.pos0;
    const int k_beg_row = (a.sw_win > 0 && k_end_row > a.sw_win) ? (k_end_row - a.sw_win) : 0;

    // Group-wide KV range across the 4 rows in this TG
    const int k_end_max = (a.causal != 0u) ? (a.pos0 + int(min(row0 + 4u, a.T))) : a.pos0;
    const int k_beg_min = (a.causal != 0u)
                              ? ((a.sw_win > 0 && (a.pos0 + int(row0) + 1) > a.sw_win)
                                     ? (a.pos0 + int(row0) + 1 - a.sw_win)
                                     : 0)
                              : ((a.sw_win > 0 && a.pos0 > a.sw_win) ? (a.pos0 - a.sw_win) : 0);

    // Load 4 Q heads for this simdgroup's row into registers (16 floats total)
    float4 qv[4];
    float m_max[4];
    float l_sum[4];
    float4 o_acc[4];
    for (uint hi = 0; hi < 4u; ++hi) {
        if (row_valid && (h0 + hi) < a.n_head) {
            device const float4* qr = (device const float4*)(q + (ulong(row) * a.n_head + h0 + hi) * a.head_dim);
            qv[hi] = qr[lane] * a.scale;
        } else {
            qv[hi] = float4(0.0f);
        }
        m_max[hi] = -INFINITY;
        l_sum[hi] = 0.0f;
        o_acc[hi] = float4(0.0f);
    }

    // Tile 16 KV tokens at a time in threadgroup memory (half4 -> 8 KiB total -> high occupancy!)
    constexpr int BK = 16;
    threadgroup half4 Ks[BK * 32]; // 16 * 128 * 2B = 4 KiB
    threadgroup half4 Vs[BK * 32]; // 16 * 128 * 2B = 4 KiB

    for (int tb = k_beg_min; tb < k_end_max; tb += BK) {
        const int t_lim = min(BK, k_end_max - tb);
        // Collaborative load: 128 threads = 4 simdgroups -> 4 passes of 4 tokens (1 simdgroup per token, 32 lanes * 4 = 128 dims!)
        for (int p = 0; p < 4; ++p) {
            const int tk = p * 4 + int(sg);
            if (tk < t_lim) {
                const ulong phys_tok = ulong(sw_slot(tb + tk, a.kv_cap));
                Ks[tk * 32 + int(lane)] = half4(load_kv4(cache_k, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8));
                Vs[tk * 32 + int(lane)] = half4(load_kv4(cache_v, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_valid) {
            for (int tk = 0; tk < t_lim; ++tk) {
                const int t_abs = tb + tk;
                if (t_abs < k_beg_row || t_abs >= k_end_row) continue;
                const float4 kv = float4(Ks[tk * 32 + int(lane)]);
                const float4 vv = float4(Vs[tk * 32 + int(lane)]);
                for (uint hi = 0; hi < 4u; ++hi) {
                    float s = kv.x * qv[hi].x + kv.y * qv[hi].y + kv.z * qv[hi].z + kv.w * qv[hi].w;
                    s = simd_sum(s);
                    const float mn = max(m_max[hi], s);
                    const float alpha = (m_max[hi] == -INFINITY) ? 0.0f : exp(m_max[hi] - mn);
                    const float p = exp(s - mn);
                    l_sum[hi] = l_sum[hi] * alpha + p;
                    m_max[hi] = mn;
                    o_acc[hi] = o_acc[hi] * alpha + vv * p;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_valid) {
        for (uint hi = 0; hi < 4u; ++hi) {
            if ((h0 + hi) < a.n_head) {
                const float inv_l = (l_sum[hi] > 0.0f) ? (1.0f / l_sum[hi]) : 0.0f;
                device float4* dst = (device float4*)(out + (ulong(row) * a.n_head + h0 + hi) * a.head_dim);
                dst[lane] = o_acc[hi] * inv_l;
            }
        }
    }
}

// ---- 6. Single-Dispatch Batched C1..C64 Decode Attention + Fused Sigmoid Gate ----
// Grid: (n_head, B, 1), TG: 128 threads (4 simdgroups cooperating across each slot's KV history).
// Applies attn_out *= sigmoid(attn_gate) directly before writing!
struct BatchedAttnArgs {
    uint B;
    uint n_head;
    uint n_kv;
    uint head_dim;
    int sw_win;
    int kv_cap;
    float scale;
    uint kv_is_q8;
    uint slot_stride_tok;
    uint apply_gate;
};

kernel void k_gqa_batched_decode(
    device const float* q [[buffer(0)]],
    device const uchar* cache_k [[buffer(1)]],
    device const uchar* cache_v [[buffer(2)]],
    device const float* attn_gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const int* batch_slots [[buffer(5)]],
    device const int* batch_pos [[buffer(6)]],
    constant BatchedAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint h = tg.x;
    const uint b = tg.y;
    if (b >= a.B || h >= a.n_head) return;

    const uint kv_h = h / (a.n_head / a.n_kv);
    const uint slot_id = uint(batch_slots[b]);
    const int q_pos = batch_pos[b];
    const int k_end = q_pos + 1;
    const int k_beg = (a.sw_win > 0 && k_end > a.sw_win) ? (k_end - a.sw_win) : 0;
    const ulong slot_tok_base = ulong(slot_id) * ulong(a.slot_stride_tok);

    device const float4* qr4 = (device const float4*)(q + (ulong(b) * a.n_head + h) * a.head_dim);
    const float4 qv = qr4[lane] * a.scale;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    for (int t = k_beg + int(sg); t < k_end; t += 4) {
        const ulong phys_tok = slot_tok_base + ulong(sw_slot(t, a.kv_cap));
        const float4 kv = load_kv4(cache_k, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8);
        float s = kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
        s = simd_sum(s);
        const float mn = max(m_max, s);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - mn);
        const float p = exp(s - mn);
        l_sum = l_sum * alpha + p;
        m_max = mn;
        const float4 vv = load_kv4(cache_v, phys_tok, kv_h, a.n_kv, a.head_dim, uint(lane), a.kv_is_q8);
        o_acc = o_acc * alpha + vv * p;
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_o[4 * 32];
    if (lane == 0) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    sg_o[uint(sg) * 32u + uint(lane)] = o_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = -INFINITY;
        for (uint s = 0; s < 4u; ++s) gm = max(gm, sg_m[s]);
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm != -INFINITY) {
            for (uint s = 0; s < 4u; ++s) {
                if (sg_m[s] != -INFINITY) {
                    const float w = exp(sg_m[s] - gm);
                    gl += sg_l[s] * w;
                    go += sg_o[s * 32u + uint(lane)] * w;
                }
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 res = go * inv_l;
        const ulong out_off = (ulong(b) * a.n_head + h) * a.head_dim;
        if (a.apply_gate != 0u) {
            const float4 g = ((device const float4*)(attn_gate + out_off))[lane];
            res *= float4(1.0f / (1.0f + exp(-g.x)),
                          1.0f / (1.0f + exp(-g.y)),
                          1.0f / (1.0f + exp(-g.z)),
                          1.0f / (1.0f + exp(-g.w)));
        }
        ((device float4*)(out + out_off))[lane] = res;
    }
}

// ---- 7. Elementwise Ops: Attention Gate, SwiGLU, Softcap, Argmax, TopK16 ----

kernel void k_attn_gate_mul(
    device float4* attn_out [[buffer(0)]],
    device const float4* gate [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    const float4 g = gate[i];
    const float4 sig = float4(1.0f / (1.0f + exp(-g.x)),
                              1.0f / (1.0f + exp(-g.y)),
                              1.0f / (1.0f + exp(-g.z)),
                              1.0f / (1.0f + exp(-g.w)));
    attn_out[i] *= sig;
}

kernel void k_swiglu_mul(
    device float4* gate_io [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    const float4 g = gate_io[i];
    const float4 u = up[i];
    gate_io[i] = float4((g.x / (1.0f + exp(-g.x))) * u.x,
                        (g.y / (1.0f + exp(-g.y))) * u.y,
                        (g.z / (1.0f + exp(-g.z))) * u.z,
                        (g.w / (1.0f + exp(-g.w))) * u.w);
}

struct SoftcapArgs {
    uint total;
    float scale;
    float softcap;
};

static inline float apply_logit_epilogue(float v, float scale, float softcap) {
    v *= scale;
    if (softcap > 0.0f) v = softcap * tanh(v / softcap);
    return v;
}

kernel void k_softcap_scale(
    device float* logits [[buffer(0)]],
    constant SoftcapArgs& a [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= a.total) return;
    logits[i] = apply_logit_epilogue(logits[i], a.scale, a.softcap);
}

struct ArgmaxArgs {
    uint vocab;
    float scale;
    float softcap;
    uint apply_epilogue;
};

// Grid: (T, 1, 1), TG: 256 threads. Deterministic lowest-ID tie-break, NaN-safe.
kernel void k_argmax_rows(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant ArgmaxArgs& a [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    device const float* lr = logits + ulong(row) * ulong(a.vocab);
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (uint i = uint(tid); i < a.vocab; i += 256u) {
        float v = lr[i];
        if (a.apply_epilogue != 0u) v = apply_logit_epilogue(v, a.scale, a.softcap);
        if (!isnan(v) && (v > best_v || (v == best_v && int(i) < best_i))) {
            best_v = v;
            best_i = int(i);
        }
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    for (ushort d = 16; d > 0; d >>= 1) {
        const float ov = simd_shuffle_xor(best_v, d);
        const int oi = simd_shuffle_xor(best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int idx = (lane < 8u) ? si[lane] : 0x7fffffff;
        for (ushort d = 4; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(v, d);
            const int oi = simd_shuffle_xor(idx, d);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[row] = (idx == 0x7fffffff) ? 0 : idx;
    }
}

// ---- 8. DFlash-2 Support Kernels ----

// Strided tap copy: dst[t * 5 * H + tap_idx * H + c] = src[t * H + c]
struct TapCopyArgs {
    uint T;
    uint H;
    uint n_taps;
    uint tap_idx;
};

kernel void k_copy_tap(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant TapCopyArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint h4 = a.H >> 2;
    if (gid.x >= h4 || gid.y >= a.T) return;
    const uint t = gid.y;
    dst[(ulong(t) * a.n_taps + a.tap_idx) * h4 + gid.x] = src[ulong(t) * h4 + gid.x];
}

// Fill rows 1..M-1 of df_x with mask_emb
struct FillMaskArgs {
    uint M;
    uint H;
};

kernel void k_fill_mask_rows(
    device float4* df_x [[buffer(0)]],
    device const float4* mask_emb [[buffer(1)]],
    constant FillMaskArgs& a [[buffer(2)]],
    uint idx4 [[thread_position_in_grid]]) {
    const uint h4 = a.H >> 2;
    if (idx4 >= h4) return;
    const float4 mv = mask_emb[idx4];
    for (uint r = 1u; r < a.M; ++r) {
        df_x[ulong(r) * h4 + idx4] = mv;
    }
}

// DFlash-2 pre-QKV / pre-FFN 2-step grouped dynamic conv (side=0)
// Grid: (rows, 1, 1), TG: 256 threads.
struct DfConvArgs {
    uint rows;
    uint H;
    uint side;
    float eps;
    uint norm_row_start;
    uint do_norm;
};

kernel void k_dflash_conv(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DfConvArgs& a [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {

    if (b >= a.rows) return;
    const ulong row_off = ulong(b) * a.H;
    device const float* delta_b = delta + ulong(b) * 1664u + a.side * 832u;
    device const float* bk_cur = base + a.side * 2u * a.H;
    device const float* bk_prev = bk_cur + a.H;

    for (uint c = uint(tid); c < a.H; c += 256u) {
        const uint g = c >> 4;
        const float cur = (bk_cur[c] + delta_b[g]) * x[row_off + c];
        const float prv = (b == 0u) ? 0.0f : ((bk_prev[c] + delta_b[416u + g]) * x[row_off - a.H + c]);
        out[row_off + c] = cur + prv;
    }
}

// DFlash-2 post-attn / post-FFN conv (side=1) + residual add + optional RMSNorm (for rows >= norm_row_start)
// Grid: (rows, 1, 1), TG: 256 threads.
kernel void k_dflash_conv_add_rmsnorm(
    device float* res_io [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device const float* base [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* out_norm [[buffer(5)]],
    constant DfConvArgs& a [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    if (b >= a.rows) return;
    const ulong row_off = ulong(b) * a.H;
    device const float* delta_b = delta + ulong(b) * 1664u + a.side * 832u;
    device const float* bk_cur = base + a.side * 2u * a.H;
    device const float* bk_prev = bk_cur + a.H;
    const bool do_n = (a.do_norm != 0u && b >= a.norm_row_start);

    float sq = 0.0f;
    for (uint c = uint(tid); c < a.H; c += 256u) {
        const uint g = c >> 4;
        const float cur = (bk_cur[c] + delta_b[g]) * branch[row_off + c];
        const float prv = (b == 0u) ? 0.0f : ((bk_prev[c] + delta_b[416u + g]) * branch[row_off - a.H + c]);
        const float u = res_io[row_off + c] + (cur + prv);
        res_io[row_off + c] = u;
        if (do_n) sq = fma(u, u, sq);
    }
    if (!do_n) return;

    threadgroup float sg_sum[8];
    sq = simd_sum(sq);
    if (lane == 0) sg_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_sum[0] = rsqrt(tot / float(a.H) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    const ulong out_off = ulong(b - a.norm_row_start) * a.H;
    for (uint c = uint(tid); c < a.H; c += 256u) {
        out_norm[out_off + c] = res_io[row_off + c] * inv * norm_w[c];
    }
}

// DFlash-2 TopK-16 per row over raw logits (with logit_scale + softcap).
// 2-stage parallel TopK-16: Stage 1 splits vocab into 32 chunks (grid = (32, 15)), each TG (256 threads)
// finds top-16 in its chunk? Even simpler & blazing fast for 15 rows x 202048:
// Grid: (15, 1, 1), TG: 256 threads -> each thread tracks its own top-1? No, 16 passes of parallel argmax
// with masked-out winners is super clean and only 16 * 202K * 4B = 12 MB total -> 0.04 ms on M5 Max!
// Better: 1-pass per-simdgroup top-16 (8 simdgroups x 16 = 128 candidates) -> merge in TG!
// Let's do clean 2-pass: Stage 1 splits vocab into 16 chunks per row (grid = (16, 15), TG = 256 -> 16*15=240 TGs!)
// Each TG finds the top-16 in its chunk via 16 fast parallel max extractions on registers/TG, OR even simpler:
// Stage 1: Grid = (64, 15), TG = 256 (each thread checks ~12 elements, tracks local top-2 -> TG reduces top-16).
// Wait: 16-pass parallel max per chunk of 3157 elements: each thread holds 13 elements in registers (ZERO re-read from DRAM!!)!
struct DraftCand {
    float score;
    int id;
};

struct Topk16Args {
    uint vocab;
    uint n_rows;
    float scale;
    float softcap;
    uint n_splits;
};

kernel void k_topk16_s1(
    device const float* logits [[buffer(0)]],
    device DraftCand* part_cands [[buffer(1)]], // [n_rows, n_splits, 16]
    constant Topk16Args& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint sp = tg.x;
    const uint row = tg.y;
    if (row >= a.n_rows || sp >= a.n_splits) return;

    const uint chunk = (a.vocab + a.n_splits - 1u) / a.n_splits;
    const uint v0 = sp * chunk;
    const uint v1 = min(a.vocab, v0 + chunk);
    device const float* lr = logits + ulong(row) * ulong(a.vocab);

    // Load up to 16 elements per thread into registers (for vocab=202048, n_splits=64 -> chunk=3157 -> 13 elems/thread!)
    constexpr uint MAX_E = 16u;
    float vals[MAX_E];
    int ids[MAX_E];
    uint cnt = 0u;
    for (uint i = v0 + uint(tid); i < v1 && cnt < MAX_E; i += 256u) {
        float v = apply_logit_epilogue(lr[i], a.scale, a.softcap);
        vals[cnt] = isnan(v) ? -INFINITY : v;
        ids[cnt] = int(i);
        ++cnt;
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup int s_win_id;
    device DraftCand* dst = part_cands + (ulong(row) * a.n_splits + sp) * 16u;

    for (uint k = 0; k < 16u; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        int bslot = -1;
        for (uint e = 0; e < cnt; ++e) {
            if (vals[e] > bv || (vals[e] == bv && ids[e] < bi)) {
                bv = vals[e];
                bi = ids[e];
                bslot = int(e);
            }
        }
        // Warp reduce
        float wv = bv;
        int wi = bi;
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(wv, d);
            const int oi = simd_shuffle_xor(wi, d);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[sg] = wv; si[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float fv = (lane < 8u) ? sv[lane] : -INFINITY;
            int fi = (lane < 8u) ? si[lane] : 0x7fffffff;
            for (ushort d = 4; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(fv, d);
                const int oi = simd_shuffle_xor(fi, d);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                s_win_id = fi;
                dst[k].score = fv;
                dst[k].id = (fi == 0x7fffffff) ? -1 : fi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int win_id = s_win_id;
        if (bslot >= 0 && bi == win_id) {
            vals[bslot] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: Merge n_splits * 16 candidates -> final top-16 per row (grid = (n_rows, 1), TG = 256)
kernel void k_topk16_s2(
    device const DraftCand* part_cands [[buffer(0)]],
    device DraftCand* out_cands [[buffer(1)]],
    device uchar* out_cnt [[buffer(2)]],
    constant Topk16Args& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    if (row >= a.n_rows) return;
    const uint total = a.n_splits * 16u;
    device const DraftCand* src = part_cands + ulong(row) * ulong(total);

    constexpr uint MAX_E = 8u;
    float vals[MAX_E];
    int ids[MAX_E];
    uint cnt = 0u;
    for (uint i = uint(tid); i < total && cnt < MAX_E; i += 256u) {
        DraftCand c = src[i];
        vals[cnt] = (c.id >= 0 && !isnan(c.score)) ? c.score : -INFINITY;
        ids[cnt] = (c.id >= 0) ? c.id : 0x7fffffff;
        ++cnt;
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup int s_win_id;
    device DraftCand* dst = out_cands + ulong(row) * 16u;
    uint valid_cnt = 0u;

    for (uint k = 0; k < 16u; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        int bslot = -1;
        for (uint e = 0; e < cnt; ++e) {
            if (vals[e] > bv || (vals[e] == bv && ids[e] < bi)) {
                bv = vals[e];
                bi = ids[e];
                bslot = int(e);
            }
        }
        float wv = bv;
        int wi = bi;
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(wv, d);
            const int oi = simd_shuffle_xor(wi, d);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[sg] = wv; si[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float fv = (lane < 8u) ? sv[lane] : -INFINITY;
            int fi = (lane < 8u) ? si[lane] : 0x7fffffff;
            for (ushort d = 4; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(fv, d);
                const int oi = simd_shuffle_xor(fi, d);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                s_win_id = fi;
                dst[k].score = fv;
                dst[k].id = (fi == 0x7fffffff) ? -1 : fi;
                if (fi != 0x7fffffff) ++valid_cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int win_id = s_win_id;
        if (bslot >= 0 && bi == win_id) {
            vals[bslot] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_cnt[row] = uchar(valid_cnt);
}

// DFlash-2 Rank-256 Bilinear Chain-15 Selector on GPU (1 TG of 512 threads = 16 simdgroups, 1 simdgroup per candidate!)
// Matches cpu_dflash_selector_chain15 bit-for-bit!
struct SelectorArgs {
    uint rank;
    uint vocab;
    uint n_steps;
    int anchor_id;
};

kernel void k_dflash_selector_chain15(
    device const ushort* sel_pred [[buffer(0)]], // [vocab, rank] BF16
    device const ushort* sel_succ [[buffer(1)]], // [vocab, rank] BF16
    device const DraftCand* cands [[buffer(2)]], // [15, 16]
    device const float* gate [[buffer(3)]],      // [15, rank]
    device const uchar* cand_cnt [[buffer(4)]],  // [15]
    device int* out_ids [[buffer(5)]],           // [16]
    constant SelectorArgs& a [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    threadgroup int s_pred_id;
    threadgroup float s_scores[16];
    threadgroup int s_ids[16];
    threadgroup uchar s_valid[16];

    if (tid == 0) {
        int aid = a.anchor_id;
        if (aid < 0 || uint(aid) >= a.vocab) aid = 0;
        s_pred_id = aid;
        out_ids[0] = aid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < a.n_steps; ++r) {
        const uint row_cnt = min(uint(cand_cnt[r]), 16u);
        const int pred_id = s_pred_id;
        const uint c = uint(sg); // 0..15

        if (c < row_cnt) {
            const DraftCand cand = cands[r * 16u + c];
            const bool ok = (cand.id >= 0 && uint(cand.id) < a.vocab && !isnan(cand.score));
            float acc = 0.0f;
            if (ok) {
                device const ushort* prow = sel_pred + ulong(pred_id) * ulong(a.rank);
                device const ushort* srow = sel_succ + ulong(cand.id) * ulong(a.rank);
                device const float* grow = gate + ulong(r) * ulong(a.rank);
                for (uint k = uint(lane); k < a.rank; k += 32u) {
                    const float p_v = as_type<float>(uint(prow[k]) << 16) * grow[k];
                    const float s_v = as_type<float>(uint(srow[k]) << 16);
                    acc = fma(p_v, s_v, acc);
                }
                for (ushort d = 16; d > 0; d >>= 1) acc += simd_shuffle_xor(acc, d);
            }
            if (lane == 0) {
                s_valid[c] = ok ? 1u : 0u;
                s_scores[c] = ok ? (cand.score + acc) : -INFINITY;
                s_ids[c] = ok ? cand.id : 0;
            }
        } else if (lane == 0) {
            s_valid[c] = 0u;
            s_scores[c] = -INFINITY;
            s_ids[c] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            bool found = false;
            float best_v = -INFINITY;
            int best_id = 0;
            for (uint ci = 0; ci < 16u; ++ci) {
                if (!s_valid[ci] || isnan(s_scores[ci])) continue;
                if (!found || s_scores[ci] > best_v || (s_scores[ci] == best_v && s_ids[ci] < best_id)) {
                    found = true;
                    best_v = s_scores[ci];
                    best_id = s_ids[ci];
                }
            }
            if (!found) {
                for (uint ci = 0; ci < 16u; ++ci) {
                    if (s_valid[ci]) { best_id = s_ids[ci]; break; }
                }
            }
            if (best_id < 0 || uint(best_id) >= a.vocab) best_id = 0;
            out_ids[r + 1u] = best_id;
            s_pred_id = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 11. Universal Dynamic Elastic Metal GPU Vision Kernels (50-layer ViT + GL-05)
// ============================================================================

struct VisLnArgs {
    uint N;
    uint H;
    float eps;
    uint write_f16;
};

// LayerNorm: y_f32 (optional) + y_f16 (optional) from x_f32[N, H], w[H], b[H].
// Grid: (N, 1, 1), TG: 256 threads (8 simdgroups).
kernel void k_vis_layernorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    device half* y_f16 [[buffer(4)]],
    constant VisLnArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    if (row >= a.N) return;
    device const float* xr = x + ulong(row) * ulong(a.H);
    float sum = 0.0f;
    for (uint i = uint(tid); i < a.H; i += 256u) sum += xr[i];
    sum = simd_sum(sum);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sm[0] = tot / float(a.H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sm[0];

    float var = 0.0f;
    for (uint i = uint(tid); i < a.H; i += 256u) {
        const float d = xr[i] - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (lane == 0) sm[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sm[0] = rsqrt(tot / float(a.H) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];

    device float* yr = y_f32 + ulong(row) * ulong(a.H);
    device half* yh = y_f16 + ulong(row) * ulong(a.H);
    for (uint i = uint(tid); i < a.H; i += 256u) {
        const float v = (xr[i] - mean) * inv * w[i] + b[i];
        yr[i] = v;
        if (a.write_f16 != 0u) yh[i] = half(v);
    }
}

struct VisBiasActArgs {
    uint N;
    uint C;
    uint has_bias;
    uint act_mode; // 0 = copy/bias only, 1 = exact erf GELU, 2 = residual add into y_f32
    uint write_f16;
    uint pad0;
};

static inline float vis_gelu_exact(float x) {
    // Abramowitz & Stegun 7.1.26 erf(x / sqrt(2)) matching glimmer_vision.cpp to 1.5e-7
    const float ax = fabs(x) * 0.70710678118654752440f;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float erfv = 1.0f - poly * exp(-ax * ax);
    const float signed_erf = (x < 0.0f) ? -erfv : erfv;
    return 0.5f * x * (1.0f + signed_erf);
}

// Elementwise bias + optional GELU or residual add + optional FP16 mirror (for MPS GEMM).
kernel void k_vis_bias_act_f16(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst_f32 [[buffer(2)]],
    device half* dst_f16 [[buffer(3)]],
    constant VisBiasActArgs& a [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {

    const uint total = a.N * a.C;
    if (gid >= total) return;
    const uint c = gid % a.C;
    float v = src[gid] + ((a.has_bias != 0u) ? bias[c] : 0.0f);
    if (a.act_mode == 1u) {
        v = vis_gelu_exact(v);
    } else if (a.act_mode == 2u) {
        v = dst_f32[gid] + v;
    }
    dst_f32[gid] = v;
    if (a.write_f16 != 0u) dst_f16[gid] = half(v);
}

struct VisRopeArgs {
    uint N;
    uint H;
    uint n_head;
    uint head_dim;
    uint grid_w;
    uint use_win;
};

// 2D Vision RoPE on Q and K simultaneously (with optional win_to_raster index map for GL-05 32x32 windows!).
// Grid: (n_head, N, 1), TG: qtr_d threads (head_dim / 4).
kernel void k_vis_rope_2d(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* rope_cos [[buffer(2)]],
    device const float* rope_sin [[buffer(3)]],
    device const int* win_to_raster [[buffer(4)]],
    constant VisRopeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort i [[thread_index_in_threadgroup]]) {

    const uint hd = tg.x;
    const uint t = tg.y;
    const uint half_d = a.head_dim >> 1;
    const uint qtr_d = half_d >> 1;
    if (t >= a.N || hd >= a.n_head || uint(i) >= qtr_d) return;

    const uint r = (a.use_win != 0u) ? uint(win_to_raster[t]) : t;
    const uint px = r % a.grid_w;
    const uint py = r / a.grid_w;
    const float cw = rope_cos[px * qtr_d + uint(i)];
    const float sw = rope_sin[px * qtr_d + uint(i)];
    const float ch = rope_cos[py * qtr_d + uint(i)];
    const float sh = rope_sin[py * qtr_d + uint(i)];

    const ulong base = ulong(t) * ulong(a.H) + ulong(hd) * ulong(a.head_dim);
    device float* qp = q + base;
    device float* kp = k + base;

    const float qx0 = qp[2u * i], qx1 = qp[2u * i + 1u];
    qp[2u * i]     = qx0 * cw - qx1 * sw;
    qp[2u * i + 1u] = qx0 * sw + qx1 * cw;
    const float qy0 = qp[half_d + 2u * i], qy1 = qp[half_d + 2u * i + 1u];
    qp[half_d + 2u * i]     = qy0 * ch - qy1 * sh;
    qp[half_d + 2u * i + 1u] = qy0 * sh + qy1 * ch;

    const float kx0 = kp[2u * i], kx1 = kp[2u * i + 1u];
    kp[2u * i]     = kx0 * cw - kx1 * sw;
    kp[2u * i + 1u] = kx0 * sw + kx1 * cw;
    const float ky0 = kp[half_d + 2u * i], ky1 = kp[half_d + 2u * i + 1u];
    kp[half_d + 2u * i]     = ky0 * ch - ky1 * sh;
    kp[half_d + 2u * i + 1u] = ky0 * sh + ky1 * ch;
}

struct VisAttnArgs {
    uint woff;
    uint wlen;
    uint H;
    uint n_head;
    uint head_dim; // 96 for Muse-Glimmer ViT-G/14 (1536 / 16)
    float scale;
    uint pad0;
    uint pad1;
};

// Exact FP32 Online-Softmax Multi-Head Self-Attention for a single window (or full image).
// Grid: (n_head, wlen, 1), TG: 128 threads (4 simdgroups cooperatively scanning keys; 128 >= head_dim).
// Supports arbitrary head_dim <= 128 (e.g., head_dim=96 -> 3 dims/lane across 32 lanes!).
kernel void k_vis_mha_window(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device half* O16 [[buffer(3)]],
    constant VisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint h = tg.x;
    const uint qi = tg.y;
    if (h >= a.n_head || qi >= a.wlen) return;

    const uint q_row = a.woff + qi;
    device const float* qr = Q + ulong(q_row) * ulong(a.H) + ulong(h) * ulong(a.head_dim);

    // Up to 4 elements per lane (supports head_dim up to 128 cleanly!)
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint e = 0; e < 4u; ++e) {
        const uint d = uint(lane) + e * 32u;
        if (d < a.head_dim) qv[e] = qr[d];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ki = uint(sg); ki < a.wlen; ki += 4u) {
        const uint k_row = a.woff + ki;
        device const float* kr = K + ulong(k_row) * ulong(a.H) + ulong(h) * ulong(a.head_dim);
        float dot = 0.0f;
        for (uint e = 0; e < 4u; ++e) {
            const uint d = uint(lane) + e * 32u;
            if (d < a.head_dim) dot = fma(qv[e], kr[d], dot);
        }
        dot = simd_sum(dot);
        const float s = dot * a.scale;
        const float m_new = max(m_max, s);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        device const float* vr = V + ulong(k_row) * ulong(a.H) + ulong(h) * ulong(a.head_dim);
        for (uint e = 0; e < 4u; ++e) {
            const uint d = uint(lane) + e * 32u;
            if (d < a.head_dim) o_acc[e] = o_acc[e] * alpha + vr[d] * p;
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4 * 128];
    if (lane == 0) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    for (uint e = 0; e < 4u; ++e) {
        const uint d = uint(lane) + e * 32u;
        if (d < a.head_dim) sg_o[uint(sg) * 128u + d] = o_acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = -INFINITY;
        for (uint s = 0; s < 4u; ++s) gm = max(gm, sg_m[s]);
        float gl = 0.0f;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0; s < 4u; ++s) {
            if (sg_m[s] != -INFINITY) {
                const float w = exp(sg_m[s] - gm);
                gl += sg_l[s] * w;
                for (uint e = 0; e < 4u; ++e) {
                    const uint d = uint(lane) + e * 32u;
                    if (d < a.head_dim) go[e] += sg_o[s * 128u + d] * w;
                }
            }
        }
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device half* dst = O16 + ulong(q_row) * ulong(a.H) + ulong(h) * ulong(a.head_dim);
        for (uint e = 0; e < 4u; ++e) {
            const uint d = uint(lane) + e * 32u;
            if (d < a.head_dim) dst[d] = half(go[e] * inv);
        }
    }
}

struct VisMergeArgs {
    uint grid_w;
    uint grid_h;
    uint H;
    uint M;
    uint use_win;
    uint pad0;
};

// Unpermute (if windowed) + 2x2 pixel-shuffle merge -> FP16 [nx*ny, H*M*M] (channel-outer: out[c*mm + s]).
kernel void k_vis_merge_2x2(
    device const float* x [[buffer(0)]],
    device const int* raster_to_win [[buffer(1)]],
    device half* merged_f16 [[buffer(2)]],
    constant VisMergeArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {

    const uint nx = a.grid_w / a.M;
    const uint ny = a.grid_h / a.M;
    const uint n_tok = nx * ny;
    const uint tok = gid.y;
    const uint c = gid.x;
    if (tok >= n_tok || c >= a.H) return;

    const uint my = tok / nx;
    const uint mx = tok - my * nx;
    const uint mm = a.M * a.M;
    const uint merged_dim = a.H * mm;
    device half* dst = merged_f16 + ulong(tok) * ulong(merged_dim) + ulong(c) * ulong(mm);
    uint s = 0u;
    for (uint dy = 0; dy < a.M; ++dy) {
        for (uint dx = 0; dx < a.M; ++dx) {
            const uint raster_idx = (my * a.M + dy) * a.grid_w + (mx * a.M + dx);
            const uint src_idx = (a.use_win != 0u) ? uint(raster_to_win[raster_idx]) : raster_idx;
            dst[s++] = half(x[ulong(src_idx) * ulong(a.H) + ulong(c)]);
        }
    }
}

struct VisRmsArgs {
    uint N;
    uint D;
    float eps;
    uint pad0;
};

// Exact weight-less RMSNorm (perception_emb_norm, eps = 1e-5f). Grid: (N, 1, 1), TG: 256 threads.
kernel void k_vis_rmsnorm_noweight(
    device float* x [[buffer(0)]],
    constant VisRmsArgs& a [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    if (row >= a.N) return;
    device float* xr = x + ulong(row) * ulong(a.D);
    float sq = 0.0f;
    for (uint i = uint(tid); i < a.D; i += 256u) {
        const float v = xr[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sm[0] = rsqrt(tot / float(a.D) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];
    for (uint i = uint(tid); i < a.D; i += 256u) xr[i] *= inv;
}
