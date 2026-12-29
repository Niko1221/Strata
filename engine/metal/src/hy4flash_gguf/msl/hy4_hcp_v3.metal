// engine/metal/src/hy4flash_gguf/msl/hy4_hcp_v3.metal
// Cleanroom Apple Silicon Metal v3 Fused 2-Dispatch iHC + Dual FP16/FP32 RMSNorm & Gate/SwiGLU Kernels:
//   Replaces the legacy 5-dispatch + 4-barrier per-sublayer iHC chain:
//     rms(12288) -> gv(fn) -> 1-TG hc_mix -> rms(3072) -> act_f16
//   with a 2-dispatch + 1-barrier high-occupancy chain (saving ~380 dispatches + barriers per verify window!):
//     1. `hy4_v3_hc_mix_part_<F>`: 24-TG split per token (grid = (n_tok, 24), 128 threads -> 24*T TGs even at T=1!).
//        Computes both sum-of-squares over 4*n_embd = 12,288 AND all nout (8 for blocks, 4 for head) dot products
//        with `fn` in ONE read of `x` (zero DRAM flat[12288] buffer!). Supports ALL GGUF weight formats via Hy4Deq16<F>
//        (F32, F16, BF16, Q8_0, Q4_K, Q6_K, Q3_K, Q2_K, Q5_K, IQ4_NL, etc.) with 100% T-invariant butterfly order!
//     2. `hy4_v3_hc_reduce_norm_acc`: 1 TG/token (grid = (n_tok), 256 threads).
//        Sums the 24 partials in fixed ascending order 0..23, computes pre/post gates, mixes the 4 streams,
//        RMSNorms in registers (no DRAM round-trip through cur!), and emits BOTH FP16 (`outh`) and FP32 (`outf`)
//        in a single pass (eliminating standalone `hy4_v2_act_f16`!).
//     3. Dual-output `hy4_v3_rmsnorm_f16`, `hy4_v3_gate_mul_f16`, and `hy4_v3_swiglu_f16` eliminating remaining
//        standalone FP32 -> FP16 activation conversion dispatches across trunk & DFly2.1!
//
// Assumes `hy4_flash_quant.metal` (Hy4Deq16<F>) and `hy4_flash_common.metal` precede this file.

#define HY4_V3_HC_STREAMS 4u
#define HY4_V3_HC_PARTS   24u
#define HY4_V3_HC_STRIDE  9u    // part[t][b][0..7] = fn dot partials, part[t][b][8] = sum of squares

struct Hy4V3HcPartArgs {
    uint n_embd;         // 3072 (total flat width K = 4 * n_embd = 12288)
    uint x_stride;       // floats between tokens of x (>= 4 * n_embd)
    uint fn_row_bytes;   // bytes per row of fn[nout][4 * n_embd]
    uint nout;           // 8 (block attn/ffn) or 4 (output head)
    uint n_parts;        // 24 (12288 / 512)
    uint part_elems;     // 512 (elements per partition, multiple of 16)
};

struct Hy4V3HcReduceArgs {
    uint n_embd;         // 3072
    uint x_stride;       // floats between tokens of x
    uint cur_stride;     // floats between tokens of optional cur output
    uint outf_stride;    // floats between tokens of optional FP32 normed output
    uint outh_stride;    // halves between tokens of optional FP16 normed output
    uint n_parts;        // 24
    uint has_post;       // 1 for block iHC (nout=8), 0 for output head (nout=4)
    uint flags;          // bit 0: write outf; bit 1: write outh; bit 2: write cur; bit 3: apply norm weight w
    float eps;           // flat 12288 RMSNorm eps
    float norm_eps;      // cur 3072 RMSNorm eps
    float hc_eps;        // hyper_connection eps
    float hc_mag;        // hyper_connection magnitude (2.0)
};

// ---- 1. 24-TG Split iHC Mix Partials (grid = (n_tok, n_parts), threads = 128) --------------------------------------
// Stages x[t][k0..k0+511] ONCE into 2 KiB threadgroup SRAM while accumulating sum-of-squares, then all 4 simdgroups
// cooperatively dot fn[0..nout-1] using exact Hy4Deq16<F> + deterministic butterfly reduction (`hy4_flash_simd_sum`).
template <int F>
kernel void hy4_v3_hc_mix_part(device const float* x [[buffer(0)]], device const uchar* fn [[buffer(1)]],
                               device float* part [[buffer(2)]], constant Hy4V3HcPartArgs& a [[buffer(3)]],
                               uint2 tb [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[512];
    threadgroup float s_ss[4];

    const uint t = tb.x;
    const uint b = tb.y;
    const uint K = HY4_V3_HC_STREAMS * a.n_embd;
    const uint k_base = b * a.part_elems;
    const uint k_lim = min(K, k_base + a.part_elems);
    const uint k_cnt = (k_lim > k_base) ? (k_lim - k_base) : 0u;
    device const float* xt = x + ulong(t) * a.x_stride + k_base;

    float ss = 0.0f;
    for (uint i = uint(tid); i < a.part_elems; i += 128u) {
        const float v = (i < k_cnt) ? xt[i] : 0.0f;
        xs[i] = v;
        ss = fma(v, v, ss);
    }
    ss = hy4_flash_simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong pbase = (ulong(t) * a.n_parts + b) * HY4_V3_HC_STRIDE;
    if (tid == 0u) {
        part[pbase + 8u] = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
    }

    // 4 simdgroups each own rows j = sg, sg + 4 (< nout); 32 lanes cover 32 chunks of 16 elements = 512 elements.
    const uint c16 = uint(lane);
    const uint k_off = c16 * 16u;
    const uint k_abs = k_base + k_off;
    const bool active_c = (k_off + 16u <= k_cnt) && (k_abs + 16u <= K);

    for (uint j = uint(sg); j < a.nout; j += 4u) {
        float acc = 0.0f;
        if (active_c) {
            float w16[16];
            Hy4Deq16<F>::run(fn + ulong(j) * a.fn_row_bytes, int(k_abs), w16);
            threadgroup const float* xp = xs + k_off;
#pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) acc = fma(xp[i], w16[i], acc);
        } else if (k_off < k_cnt && k_abs < K) {
            // Tail guard for any synthetic non-multiple-of-16 K
            float w16[16];
            Hy4Deq16<F>::run(fn + ulong(j) * a.fn_row_bytes, int(k_abs & ~15u), w16);
            const uint rem = min(16u, k_cnt - k_off);
            for (uint i = 0u; i < rem; ++i) acc = fma(xs[k_off + i], w16[i], acc);
        }
        acc = hy4_flash_simd_sum(acc);
        if (lane == 0u) part[pbase + j] = acc;
    }
}

#define HY4_V3_HC_PART_(F) template [[host_name("hy4_v3_hc_mix_part_" #F)]] \
    kernel decltype(hy4_v3_hc_mix_part<F>) hy4_v3_hc_mix_part<F>;
#define HY4_V3_HC_PART(F) HY4_V3_HC_PART_(F)
HY4_V3_HC_PART(T_F32) HY4_V3_HC_PART(T_F16) HY4_V3_HC_PART(T_BF16) HY4_V3_HC_PART(T_Q8_0)
HY4_V3_HC_PART(T_Q4_K) HY4_V3_HC_PART(T_Q6_K) HY4_V3_HC_PART(T_Q3_K) HY4_V3_HC_PART(T_Q2_K)
HY4_V3_HC_PART(T_Q5_K) HY4_V3_HC_PART(T_IQ4_NL) HY4_V3_HC_PART(T_IQ4_XS)

// ---- 2. Fused iHC Finalize + Stream Mix + Dual FP16/FP32 RMSNorm (grid = (n_tok), threads = 256) -------------------
// Sums 24 partials in fixed ascending order -> pre/post gates -> cur = sum_h x[h]*pre[h] -> RMSNorm -> outh + outf.
// Holds up to 16 floats/thread (n_embd <= 4096) in registers so cur never needs a DRAM round-trip!
kernel void hy4_v3_hc_reduce_norm_acc(device const float* x [[buffer(0)]], device const float* part [[buffer(1)]],
                                      device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                                      device float* pre_out [[buffer(4)]], device float* post_out [[buffer(5)]],
                                      device float* cur_out [[buffer(6)]], device const float* norm_w [[buffer(7)]],
                                      device half* outh [[buffer(8)]], device float* outf [[buffer(9)]],
                                      constant Hy4V3HcReduceArgs& a [[buffer(10)]],
                                      uint tok [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[HY4_FLASH_TG_SG];
    threadgroup float tot[HY4_V3_HC_STRIDE];
    threadgroup float sp[HY4_V3_HC_STREAMS];

    if (tid < HY4_V3_HC_STRIDE) {
        float acc = 0.0f;
        for (uint b = 0u; b < a.n_parts; ++b) {
            acc += part[(ulong(tok) * a.n_parts + b) * HY4_V3_HC_STRIDE + tid];
        }
        tot[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float inv = precise::rsqrt(tot[8] / float(HY4_V3_HC_STREAMS * a.n_embd) + a.eps);
        for (uint h = 0u; h < HY4_V3_HC_STREAMS; ++h) {
            const float pr = hy4_flash_sigmoid(tot[h] * inv * scale[0] + base[h]) + a.hc_eps;
            sp[h] = pr;
            pre_out[ulong(tok) * HY4_V3_HC_STREAMS + h] = pr;
            if (a.has_post != 0u) {
                post_out[ulong(tok) * HY4_V3_HC_STREAMS + h] =
                    hy4_flash_sigmoid(tot[HY4_V3_HC_STREAMS + h] * inv * scale[1] + base[HY4_V3_HC_STREAMS + h]) *
                        a.hc_mag +
                    a.hc_eps;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* xt = x + ulong(tok) * a.x_stride;
    const float p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3];
    const uint E = a.n_embd;
    const bool write_cur  = (a.flags & 4u) != 0u;
    const bool write_outf = (a.flags & 1u) != 0u;
    const bool write_outh = (a.flags & 2u) != 0u;
    const bool use_w      = (a.flags & 8u) != 0u;

    device float* cr = write_cur  ? (cur_out + ulong(tok) * a.cur_stride)  : nullptr;
    device float* yf = write_outf ? (outf    + ulong(tok) * a.outf_stride) : nullptr;
    device half*  yh = write_outh ? (outh    + ulong(tok) * a.outh_stride) : nullptr;

    float v[16];
    float ss = 0.0f;
    uint slot = 0u;
    for (uint d = uint(tid); d < E; d += HY4_FLASH_TG, ++slot) {
        const float c = fma(xt[3ul * E + d], p3,
                            fma(xt[2ul * E + d], p2,
                                fma(xt[1ul * E + d], p1, xt[d] * p0)));
        if (slot < 16u) v[slot] = c;
        if (write_cur) cr[d] = c;
        ss = fma(c, c, ss);
    }
    const float inv2 = precise::rsqrt(hy4_flash_tg_sum(ss, sh, sg, lane) / float(E) + a.norm_eps);

    slot = 0u;
    for (uint d = uint(tid); d < E; d += HY4_FLASH_TG, ++slot) {
        const float c = (slot < 16u) ? v[slot]
                                     : fma(xt[3ul * E + d], p3,
                                           fma(xt[2ul * E + d], p2,
                                               fma(xt[1ul * E + d], p1, xt[d] * p0)));
        const float o = use_w ? (c * inv2 * norm_w[d]) : (c * inv2);
        if (write_outf) yf[d] = o;
        if (write_outh) yh[d] = half(clamp(o, -65504.0f, 65504.0f));
    }
}

// ---- 3. Dual-Output FP16 + FP32 RMSNorm (eliminates standalone act_f16 after q_a_norm, dfly norms, head norm) ------
struct Hy4V3RmsF16Args {
    uint n;
    uint x_stride;
    uint outf_stride;
    uint outh_stride;
    float eps;
    uint flags;          // bit 0: write outf; bit 1: write outh; bit 2: apply norm weight w
};

// grid (rows), threads HY4_FLASH_TG (256).
kernel void hy4_v3_rmsnorm_f16(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                               device float* outf [[buffer(2)]], device half* outh [[buffer(3)]],
                               constant Hy4V3RmsF16Args& a [[buffer(4)]],
                               uint3 tgp [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    device const float* xr = x + ulong(tgp.x) * a.x_stride;
    threadgroup float part[HY4_FLASH_TG_SG];
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += HY4_FLASH_TG) {
        const float v = xr[i];
        ss = fma(v, v, ss);
    }
    const float sc = precise::rsqrt(hy4_flash_tg_sum(ss, part, sg, lane) / float(a.n) + a.eps);
    const bool write_f = (a.flags & 1u) != 0u;
    const bool write_h = (a.flags & 2u) != 0u;
    const bool use_w   = (a.flags & 4u) != 0u;
    device float* yf = write_f ? (outf + ulong(tgp.x) * a.outf_stride) : nullptr;
    device half*  yh = write_h ? (outh + ulong(tgp.x) * a.outh_stride) : nullptr;
    for (uint i = tid; i < a.n; i += HY4_FLASH_TG) {
        const float v = xr[i] * sc;
        const float o = use_w ? (v * w[i]) : v;
        if (write_f) yf[i] = o;
        if (write_h) yh[i] = half(clamp(o, -65504.0f, 65504.0f));
    }
}

// ---- 4. Dual-Output FP16 + FP32 Attention Gate Multiply & Clamped SwiGLU -------------------------------------------
// Eliminates standalone act_f16 before `attn_output` (42 + 5 layers) and `ffn_down` (dense/DFly/shared).
struct Hy4V3ElemF16Args {
    uint n;
    uint a_stride;
    uint b_stride;
    uint outf_stride;
    uint outh_stride;
    uint flags;          // bit 0: write outf; bit 1: write outh
    float limit;         // SwiGLU clamp limit (INFINITY for unclamped)
};

// out = kqv * sigmoid(gproj). grid (ceil(n / 256), rows), threads 256.
kernel void hy4_v3_gate_mul_f16(device const float* kqv [[buffer(0)]], device const float* gproj [[buffer(1)]],
                                device float* outf [[buffer(2)]], device half* outh [[buffer(3)]],
                                constant Hy4V3ElemF16Args& a [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.n) return;
    const float v = kqv[ulong(gid.y) * a.a_stride + gid.x] *
                    hy4_flash_sigmoid(gproj[ulong(gid.y) * a.b_stride + gid.x]);
    if (a.flags & 1u) outf[ulong(gid.y) * a.outf_stride + gid.x] = v;
    if (a.flags & 2u) outh[ulong(gid.y) * a.outh_stride + gid.x] = half(clamp(v, -65504.0f, 65504.0f));
}

// out = silu(min(g, limit)) * clamp(u, -limit, limit). grid (ceil(n / 256), rows), threads 256.
kernel void hy4_v3_swiglu_f16(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                              device float* outf [[buffer(2)]], device half* outh [[buffer(3)]],
                              constant Hy4V3ElemF16Args& a [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.n) return;
    const float gv = min(g[ulong(gid.y) * a.a_stride + gid.x], a.limit);
    const float uv = clamp(u[ulong(gid.y) * a.b_stride + gid.x], -a.limit, a.limit);
    const float v = (gv / (1.0f + precise::exp(-gv))) * uv;
    if (a.flags & 1u) outf[ulong(gid.y) * a.outf_stride + gid.x] = v;
    if (a.flags & 2u) outh[ulong(gid.y) * a.outh_stride + gid.x] = half(clamp(v, -65504.0f, 65504.0f));
}
