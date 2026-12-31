// expert_fast.cuh - STRATA_EXPERT_FAST=1: moe_sh9_q4.cuh's gate/up and down kernels for IQ4_XS experts with fewer loads, bit for bit the same
// results.  native_expert_grouped_sh9 (iq_kernels.cu) launches them; layers in other formats keep the default kernels.
//
// With every weight in the cache the default kernels still need more than half of their time.  Here they load less often: 3 instead of 7 loads for 32
// weights, 3 instead of 9 for the activations they meet.  (The q8 values of a block are staged in the order in which the 4-bit words hold their
// weights, so that unpacked words need no reordering, and on 16-byte borders; the block's scale is staged as a float.)  All weights of a pass are
// fetched at once instead of step by step, and the down kernel fetches its own while gate and up still finish; that is about half of the gain.
// The integer sums are the same numbers in another order; every floating-point operation is the default kernels', in the same order.
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)

namespace {

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
// ---- IQ4_XS with wide loads.  The q8 values of an activation block are staged in the order in which the 4-bit words hold their weights (low nibble,
// high nibble, low, high: weights i, i + 16, i + 1, i + 17), so the unpacked words need no reordering; the integer sum is the same.
struct FastW23 { uint32_t v[8]; int ls; float dw; };
__device__ __forceinline__ void fast_unpack23(uint32_t q, uint32_t& a, uint32_t& b) {   // kvalues_iq4nl, four values a word
    const uint32_t at = q & 0x77777777u, half = ((q >> 1) & 0x44444444u) | 0x32103210u;
    a = __byte_perm(__byte_perm(0xBFAD9881u, 0xF6EADDCFu, at), __byte_perm(0x26190D01u, 0x71594535u, at), half);
    b = __byte_perm(__byte_perm(0xBFAD9881u, 0xF6EADDCFu, at >> 16), __byte_perm(0x26190D01u, 0x71594535u, at >> 16), half >> 16);
}
__device__ __forceinline__ float fast_dot23(const FastW23& w, const uint32_t* x, int k, int d_at) {   // x: one entry's staged activations, block k
    const uint4 a = reinterpret_cast<const uint4*>(x)[2 * k], b = reinterpret_cast<const uint4*>(x)[2 * k + 1];
    int s = STRATA_DP4A((int) w.v[0], (int) a.x, 0);
    s = STRATA_DP4A((int) w.v[1], (int) a.y, s);
    s = STRATA_DP4A((int) w.v[2], (int) a.z, s);
    s = STRATA_DP4A((int) w.v[3], (int) a.w, s);
    s = STRATA_DP4A((int) w.v[4], (int) b.x, s);
    s = STRATA_DP4A((int) w.v[5], (int) b.y, s);
    s = STRATA_DP4A((int) w.v[6], (int) b.z, s);
    s = STRATA_DP4A((int) w.v[7], (int) b.w, s);
    s *= w.ls;
    const float d = w.dw * reinterpret_cast<const float*>(x)[d_at + k];
    return d * s;
}
// 32 weights, item `it` (0..7) of block kbx: fetched (d | scales_h << 16, scales_l; then the codes), and unpacked
struct FastR23 { uint2 h, q0, q1; };
__device__ __forceinline__ FastR23 fast_fetch23(const uint8_t* row, int kbx, int it) {
    const uint2* b = reinterpret_cast<const uint2*>(row + kbx * 136);
    return {b[0], b[1 + 2 * it], b[2 + 2 * it]};
}
__device__ __forceinline__ FastW23 fast_open23(const FastR23& f, int it) {
    FastW23 r;
    fast_unpack23(f.q0.x, r.v[0], r.v[1]);
    fast_unpack23(f.q0.y, r.v[2], r.v[3]);
    fast_unpack23(f.q1.x, r.v[4], r.v[5]);
    fast_unpack23(f.q1.y, r.v[6], r.v[7]);
    r.ls = (int) (((f.h.y >> (4 * it)) & 15u) | (((f.h.x >> (16 + 2 * it)) & 3u) << 4)) - 32;
    const uint16_t d = (uint16_t) f.h.x;
    r.dw = __half2float(*reinterpret_cast<const __half*>(&d));
    return r;
}
// two rows (gate or up), one warp
template<int NTC>
__device__ __forceinline__ void fast_gu_pass(const uint8_t* w0, const uint8_t* w1, const uint32_t* x, int lane, int i0, int i1, float (*res)[64]) {
    const int it = lane & 7, k0 = lane >> 3, k1 = k0 + 4;
    const FastR23 a0 = fast_fetch23(w0, k0, it), b0 = fast_fetch23(w1, k0, it), a1 = fast_fetch23(w0, k1, it), b1 = fast_fetch23(w1, k1, it);
    float s0[NTC], s1[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
    { const FastW23 w = fast_open23(a0, it);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s0[j] += fast_dot23(w, x + j * 576, lane, 512); }
    { const FastW23 w = fast_open23(b0, it);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s1[j] += fast_dot23(w, x + j * 576, lane, 512); }
    { const FastW23 w = fast_open23(a1, it);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s0[j] += fast_dot23(w, x + j * 576, lane + 32, 512); }
    { const FastW23 w = fast_open23(b1, it);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s1[j] += fast_dot23(w, x + j * 576, lane + 32, 512); }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float a = warp_sum(s0[j]);
        const float b = warp_sum(s1[j]);
        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
    }
}
// one down row, 8 lanes
template<int NTC>
__device__ __forceinline__ void fast_down_pass(const FastR23& f0, const FastR23& f1, const uint32_t* h, const int32_t* dst, int slane, int r, float* out) {
    float s[NTC];
    { const FastW23 o = fast_open23(f0, slane);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s[j] = __fadd_rn(0.0f, fast_dot23(o, h + j * 144, slane, 128)); }
    { const FastW23 o = fast_open23(f1, slane);
#pragma unroll
      for (int j = 0; j < NTC; ++j) s[j] = __fadd_rn(s[j], fast_dot23(o, h + j * 144, slane + 8, 128)); }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        float v = s[j];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (slane == 0) out[(size_t) dst[j] * 2048 + r] = v;
    }
}

// ---- the shared expert (Q8_0): moe_sh9_q4.cuh's order of sums, one row a warp, wide loads
struct FastW8 { int q0, q1; float d; };
__device__ __forceinline__ FastW8 fast_load8(const uint8_t* row, int kbx, int quarter) {   // 8 weights of block kbx; the blocks have 34 bytes
    const int at = kbx * 34 + 2 + quarter * 8;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(row + (at & ~3));
    const uint32_t a = p[0], b = p[1], c = (at & 2) != 0 ? p[2] : 0u;   // (an aligned group needs no third word, and the last one has none)
    const unsigned sh = (unsigned) (at & 2) * 8u;
    FastW8 r;
    r.q0 = (int) __funnelshift_r(a, b, sh);
    r.q1 = (int) __funnelshift_r(b, c, sh);
    r.d = __half2float(*reinterpret_cast<const __half*>(row + kbx * 34));
    return r;
}
__device__ __forceinline__ float fast_dot8(const FastW8& w, const uint32_t* x, int kbx, int quarter, int d_at) {
    const uint2 u = reinterpret_cast<const uint2*>(x)[kbx * 4 + quarter];
    int s = STRATA_DP4A(w.q0, (int) u.x, 0);
    s = STRATA_DP4A(w.q1, (int) u.y, s);
    const float d8 = reinterpret_cast<const float*>(x)[d_at + kbx];
    return w.d * d8 * ((float) s);
}
// two rows of the shared expert, one warp
template<int NTC>
__device__ __forceinline__ void fast_shared_gu_pass(const uint8_t* w0, const uint8_t* w1, const uint32_t* x, int lane, int i0, int i1, float (*res)[64]) {
    const int quarter = lane & 3;
    float s0[NTC], s1[NTC];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int ka = 8 * w + (lane >> 2), kb = ka + 32;
        const FastW8 a0 = fast_load8(w0, ka, quarter), a1 = fast_load8(w0, kb, quarter), b0 = fast_load8(w1, ka, quarter), b1 = fast_load8(w1, kb, quarter);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            float t = __fadd_rn(0.0f, fast_dot8(a0, x + j * 576, ka, quarter, 512));
            t += fast_dot8(a1, x + j * 576, kb, quarter, 512);
            s0[j] = w == 0 ? t : __fadd_rn(s0[j], t);
            float u = __fadd_rn(0.0f, fast_dot8(b0, x + j * 576, ka, quarter, 512));
            u += fast_dot8(b1, x + j * 576, kb, quarter, 512);
            s1[j] = w == 0 ? u : __fadd_rn(s1[j], u);
        }
    }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float a = warp_sum(s0[j]);
        const float b = warp_sum(s1[j]);
        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
    }
}
template<int NTC>
__device__ __forceinline__ void fast_shared_down_pass(const uint8_t* w0, const uint8_t* w1, const uint32_t* h, int lane, float* y0, float* y1) {
    const int quarter = lane & 3, ka = lane >> 2, kb = ka + 8;
    const FastW8 a0 = fast_load8(w0, ka, quarter), a1 = fast_load8(w0, kb, quarter), b0 = fast_load8(w1, ka, quarter), b1 = fast_load8(w1, kb, quarter);
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float a = __fadd_rn(__fadd_rn(0.0f, fast_dot8(a0, h + j * 144, ka, quarter, 128)), __fadd_rn(0.0f, fast_dot8(a1, h + j * 144, kb, quarter, 128)));
        const float b = __fadd_rn(__fadd_rn(0.0f, fast_dot8(b0, h + j * 144, ka, quarter, 128)), __fadd_rn(0.0f, fast_dot8(b1, h + j * 144, kb, quarter, 128)));
        const float u = warp_sum(a), v = warp_sum(b);
        if (lane == 0) { y0[(size_t) j * 2048] = u; y1[(size_t) j * 2048] = v; }
    }
}
// n_blk activation blocks of one entry for the passes above: 8 words of q8 values a block (WOVEN: the order of the 4-bit words), then a float a block
template<bool WOVEN>
__device__ __forceinline__ void fast_stage(const block_q8_1* src_, int n_blk, uint32_t* dst, int tid, int nt) {
    const int* src = reinterpret_cast<const int*>(src_);
    for (int i = tid; i < n_blk * 8; i += nt) {
        const int* q = src + (i >> 3) * 9 + 1;
        const int w = i & 7;
        dst[i] = WOVEN ? __byte_perm((uint32_t) q[w >> 1], (uint32_t) q[(w >> 1) + 4], (w & 1) ? 0x7362u : 0x5140u) : (uint32_t) q[w];
    }
    if (tid < n_blk) reinterpret_cast<float*>(dst)[n_blk * 8 + tid] = __low2float(src_[tid].ds);
}
#define FAST_BY_COUNT(n, F, ...) \
    switch (n) { case 1: F<1>(__VA_ARGS__); break; case 2: F<2>(__VA_ARGS__); break; case 3: F<3>(__VA_ARGS__); break; default: F<4>(__VA_ARGS__); break; }
#endif

// gate and up: moe_sh9_q4.cuh's native_gu_fused_iq_sh9_kernel<23, true>
__global__ void __launch_bounds__(512, 2) native_gu_fast23_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                                                  const int32_t* ent_tok, const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq,
                                                                  const uint8_t* sh_gate, const uint8_t* sh_up, block_q8_1* sh_hq, int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    __threadfence();   // the down kernel below reads the plan before its own wait
    pdl_trigger();
    constexpr int NT = 512, xb = 64, hb = 16;
    __shared__ float res[4][64];
    __shared__ __align__(16) uint32_t sx[4 * 576];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, bx = (int) blockIdx.x;
    const bool shared = blockIdx.y == 0;
    int e0 = 0, e1 = sh_ntok;
    const uint8_t *gate = sh_gate, *up = sh_up;
    if (!shared) {
        const int g = (int) blockIdx.y - 1;
        const int ng = *n_groups;
        e0 = grp_start[g];
        e1 = grp_start[g + 1];
        gate = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (g >= ng || e0 >= e1) return;
        if (gate == nullptr) {
            iq_record_null_expert();
            iq_zero_hq_tile(hq, hb, bx, e0, e1, tid, NT);
            return;
        }
        up = gate + L.up_off;
    }
    const size_t row = shared ? (size_t) 2176 : L.gu_row;
    for (int c0 = e0; c0 < e1; c0 += 4) {
        const int cn = min(4, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            if (shared) fast_stage<false>(xq + (size_t) (c0 + j) * xb, xb, sx + j * 576, tid, NT);
            else fast_stage<true>(xq + (size_t) ent_tok[c0 + j] * xb, xb, sx + j * 576, tid, NT);
        }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const uint8_t* w0 = (p == 0 ? gate : up) + (size_t) (bx * 32 + warp) * row;
            const uint8_t* w1 = w0 + 16 * row;
            const int i0 = p * 32 + warp;
            if (shared) FAST_BY_COUNT(cn, fast_shared_gu_pass, w0, w1, sx, lane, i0, i0 + 16, res)
            else FAST_BY_COUNT(cn, fast_gu_pass, w0, w1, sx, lane, i0, i0 + 16, res)
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = shared ? __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu) : __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(shared ? sh9_fast_div(amax, 127.0f) : amax / 127.0f);
            const int8_t q = shared ? sh9_q8_1_quant_fast(xi, d, amax) : q8_1_quant(xi, d, amax);
            block_q8_1* y = (shared ? sh_hq : hq) + (size_t) (c0 + warp) * hb + bx;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#endif
}

// down: moe_sh9_q4.cuh's native_down_lds_iq_sh9_kernel<23, true>; only behind the kernel above
__global__ void __launch_bounds__(512, 2) native_down_fast23_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                                                    const int32_t* ent_dst, const block_q8_1* hq, NativeExpertLayout L, float* out,
                                                                    const uint8_t* sh_down, const block_q8_1* sh_hq, float* sh_out, int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    // The kernel before is always native_gu_fast23_kernel, which waits, fences and then lets this one start; so the plan is complete already, and the
    // experts' rows can be on their way while gate and up finish.  The hidden vectors are read behind the wait.
    if (blockIdx.y == 0) {
        pdl_wait();
        __threadfence();
        pdl_trigger();
    }
    constexpr int NT = 512, hb = 16;
    __shared__ __align__(16) uint32_t sh[4 * 144];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, bx = (int) blockIdx.x;
    if (blockIdx.y == 0) {
        for (int c0 = 0; c0 < sh_ntok; c0 += 4) {
            const int cn = min(4, sh_ntok - c0);
            __syncthreads();
            for (int j = 0; j < cn; ++j) fast_stage<false>(sh_hq + (size_t) (c0 + j) * hb, hb, sh + j * 144, tid, NT);
            __syncthreads();
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int r0 = bx * 64 + p * 32 + warp;
                const uint8_t* w0 = sh_down + (size_t) r0 * 544;
                float* y = sh_out + (size_t) c0 * 2048 + r0;
                FAST_BY_COUNT(cn, fast_shared_down_pass, w0, w0 + 16 * 544, sh, lane, y, y + 16)
            }
        }
        return;
    }
    const int g = (int) blockIdx.y - 1;
    const int ng = *n_groups, e0 = grp_start[g], e1 = grp_start[g + 1];   // (through L1: every warp of every block reads these few words)
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (g >= ng || e0 >= e1) return;
    if (blob == nullptr) {
        pdl_wait();
        __threadfence();
        pdl_trigger();
        iq_record_null_expert();
        iq_zero_down_rows(out, ent_dst, 2048, bx * 64, 64, e0, e1, tid, NT);
        return;
    }
    const int r = bx * 64 + (tid >> 3);
    const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
    const FastR23 f0 = fast_fetch23(w, 0, tid & 7), f1 = fast_fetch23(w, 1, tid & 7);
    pdl_wait();
    __threadfence();
    pdl_trigger();
    for (int c0 = e0; c0 < e1; c0 += 4) {
        const int cn = min(4, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) fast_stage<true>(hq + (size_t) (c0 + j) * hb, hb, sh + j * 144, tid, NT);
        __syncthreads();
        FAST_BY_COUNT(cn, fast_down_pass, f0, f1, sh, ent_dst + c0, tid & 7, r, out)
    }
#endif
}

}  // namespace

#endif
