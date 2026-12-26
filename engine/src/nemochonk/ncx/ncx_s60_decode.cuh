// ncx_s60_decode.cuh - FP16 routed expert kernels for sm_60 (Tesla P100), used by decode steps and small verify windows.
// GP100 has no __dp4a and no tensor cores, but HFMA2 multiplies two FP16 weights per instruction. Each block expands the weight codes once into a
// shared-memory table of FP16 pairs, so a code byte / index becomes one lookup instead of per-weight unpacking. Activations are scaled per 128-chunk
// to |x| <= 16: with |weight| < 8 an 8-term FP16 sum stays below 1024 and cannot overflow. Every lane sum is widened to FP32 before it is reduced.
// Opt-in: NCX_EXPERT_F16=1 (rounding differs from the FP32 kernels).
// Included from ncx_kernels.cu inside namespace ncx (uses warp_fwht128, act_relu2 and the ncx_codec.cuh helpers).
#pragma once
static int g_expert_f16 = 0;
void set_expert_f16(bool on) { g_expert_f16 = on ? 1 : 0; }

namespace s60d {
__device__ __forceinline__ uint32_t h2bits(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t*>(&h); }

constexpr int NP = 4;  // row groups per block
template <int CODE> struct Raw { float eff; uint32_t a; };

template <int CODE>
__device__ __forceinline__ void load_raw(const uint8_t* base, int rows, int K, int row, int sbi, int lane, Raw<CODE>& r) {
    if (CODE == DC_MX) {
        r.a = *reinterpret_cast<const uint32_t*>(base + (size_t)row * (K >> 1) + (size_t)sbi * 128 + lane * 4);
        const uint32_t e = base[(size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8 + (lane >> 2)];
        r.eff = ue8m0_f((int)e);
        return;
    }
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)(CODE == DC_S3 ? 102 : 70);
    const uint16_t hb = *reinterpret_cast<const uint16_t*>(sb);
    r.eff = __half2float(*reinterpret_cast<const __half*>(&hb)) * ((float)sb[2 + (lane >> 3)] * (CODE == DC_E8P ? 32.0f / 255.0f : 1.0f / 255.0f));
    r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
    if (CODE == DC_S3) r.a |= (uint32_t)sb[70 + lane] << 16;
}

__device__ __forceinline__ __half2 u2h(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
// 8 weights of this lane x 8 activations (4 half2) -> float
template <int CODE>
__device__ __forceinline__ float dot8(const Raw<CODE>& r, const uint4& x, const uint32_t* tab) {
    __half2 acc;
    if (CODE == DC_E8P) {
        const uint4 w = *reinterpret_cast<const uint4*>(tab + (r.a & 255u) * 4);
        const uint32_t s = r.a >> 8;
        acc = __hmul2(u2h(w.x ^ ((s << 15) & 0x8000u) ^ ((s << 30) & 0x80000000u)), u2h(x.x));
        acc = __hfma2(u2h(w.y ^ ((s << 13) & 0x8000u) ^ ((s << 28) & 0x80000000u)), u2h(x.y), acc);
        acc = __hfma2(u2h(w.z ^ ((s << 11) & 0x8000u) ^ ((s << 26) & 0x80000000u)), u2h(x.z), acc);
        acc = __hfma2(u2h(w.w ^ ((s << 9) & 0x8000u) ^ ((s << 24) & 0x80000000u)), u2h(x.w), acc);
    } else if (CODE == DC_MX) {
        acc = __hmul2(u2h(tab[r.a & 255u]), u2h(x.x));
        acc = __hfma2(u2h(tab[(r.a >> 8) & 255u]), u2h(x.y), acc);
        acc = __hfma2(u2h(tab[(r.a >> 16) & 255u]), u2h(x.z), acc);
        acc = __hfma2(u2h(tab[r.a >> 24]), u2h(x.w), acc);
    } else {
        const uint32_t lo = r.a, hi = r.a >> 16;
        acc = __hmul2(u2h(tab[(lo & 15u) | ((hi << 4) & 48u)]), u2h(x.x));
        acc = __hfma2(u2h(tab[((lo >> 4) & 15u) | ((hi << 2) & 48u)]), u2h(x.y), acc);
        acc = __hfma2(u2h(tab[((lo >> 8) & 15u) | (hi & 48u)]), u2h(x.z), acc);
        acc = __hfma2(u2h(tab[((lo >> 12) & 15u) | ((hi >> 2) & 48u)]), u2h(x.w), acc);
    }
    const float2 f = __half22float2(acc);
    return (f.x + f.y) * r.eff;
}
// one table entry per thread: E8P code -> 8 magnitudes / 32, E2M1 byte -> 2 values, S3 (two low pairs | two high bits << 4) -> 2 values
__device__ __forceinline__ void build_table(int code, const uint8_t* e8p, uint32_t* tab, int tid) {
    if (code == DC_E8P) {
        const uint2 m = *reinterpret_cast<const uint2*>(e8p + tid * 8);
        const auto pair = [](uint32_t v) { return h2bits((float)(v & 255u) * (1.f / 32.f), (float)((v >> 8) & 255u) * (1.f / 32.f)); };
        *reinterpret_cast<uint4*>(tab + tid * 4) = make_uint4(pair(m.x), pair(m.x >> 16), pair(m.y), pair(m.y >> 16));
    } else if (code == DC_MX) {
        tab[tid] = h2bits(e2m1_val(tid & 15), e2m1_val(tid >> 4));
    } else if (tid < 64) {
        tab[tid] = h2bits((float)((tid & 3) | ((tid >> 4 & 1) << 2)) - 3.5f, (float)((tid >> 2 & 3) | ((tid >> 5 & 1) << 2)) - 3.5f);
    }
}
// chunk of 128 activations held 4 per lane -> halves scaled to |x| <= 16, scale to undo it
__device__ __forceinline__ void put_chunk(const float (&v)[4], int ch, int lane, __half* xs, float* sc) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float inv = m > 1e-30f ? 16.f / m : 0.f;  // a denormal max would make inv infinite, and 0 * inf is NaN
    uint2 p;
    p.x = h2bits(v[0] * inv, v[1] * inv);
    p.y = h2bits(v[2] * inv, v[3] * inv);
    *reinterpret_cast<uint2*>(xs + ch * 128 + lane * 4) = p;
    if (lane == 0) sc[ch] = m * (1.f / 16.f);
}
__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int CODE>
__device__ __forceinline__ void w1_body(const ExpDesc& d, int p, int warp, int lane, const __half* xs, const float* sc, const uint32_t* tab, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    #pragma unroll 1
    for (int ps = 0; ps < NP; ++ps) {
        const int r0 = ((blockIdx.x * NP + ps) * 8 + warp) * 2;
        Raw<CODE> rr[2][3];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int s = 0; s < 3; ++s) load_raw<CODE>(d.base, ROWS, COLS, r0 + j, s, lane, rr[j][s]);
        float a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const uint4 x = *reinterpret_cast<const uint4*>(xs + s * 256 + lane * 8);
            const float c = sc[s * 2 + (lane >> 4)];
            a0 += dot8<CODE>(rr[0][s], x, tab) * c;
            a1 += dot8<CODE>(rr[1][s], x, tab) * c;
        }
        a0 = wsum(a0); a1 = wsum(a1);
        if (lane == 0) *reinterpret_cast<float2*>(h + (size_t)p * ROWS + r0) = make_float2(a0, a1);
    }
}
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const __nv_bfloat16* __restrict__ zb,
                       const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h, int p_off) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 600
    __shared__ __align__(16) __half xs[768];
    __shared__ __align__(16) uint32_t tb[1024];
    __shared__ float sc[6];
    const int idx = (int)blockIdx.y + p_off, p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 6) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)(p / K10) * 768 + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        put_chunk(v, warp, lane, xs, sc);
    }
    build_table(d.c1, e8p, tb, threadIdx.x);
    __syncthreads();
    if (d.c1 == DC_E8P) w1_body<DC_E8P>(d, p, warp, lane, xs, sc, tb, h);
    else if (d.c1 == DC_MX) w1_body<DC_MX>(d, p, warp, lane, xs, sc, tb, h);
    else w1_body<DC_S3>(d, p, warp, lane, xs, sc, tb, h);
#endif
}

// W2: warp w owns superblocks 2w, 2w+1 of the 16; rows go through 4 at a time
template <int CODE>
__device__ __forceinline__ void w2_body(const ExpDesc& d, int p, int warp, int lane, const __half* xs, const float* sc, const uint32_t* tab, float (*part)[8], float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    const uint8_t* base = d.base + d.w2off;
    const uint4 x0 = *reinterpret_cast<const uint4*>(xs + (warp * 2) * 256 + lane * 8), x1 = *reinterpret_cast<const uint4*>(xs + (warp * 2 + 1) * 256 + lane * 8);
    const float c0 = sc[warp * 4 + (lane >> 4)], c1 = sc[warp * 4 + 2 + (lane >> 4)];
    #pragma unroll 1
    for (int ps = 0; ps < NP; ++ps) {
        const int r0 = (blockIdx.x * NP + ps) * 8;
        #pragma unroll 1
        for (int q = 0; q < 8; q += 4) {
            Raw<CODE> rr[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                load_raw<CODE>(base, ROWS, COLS, r0 + q + j, warp * 2, lane, rr[j][0]);
                load_raw<CODE>(base, ROWS, COLS, r0 + q + j, warp * 2 + 1, lane, rr[j][1]);
            }
            float a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = dot8<CODE>(rr[j][0], x0, tab) * c0 + dot8<CODE>(rr[j][1], x1, tab) * c1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { const float v = wsum(a[j]); if (lane == 0) part[warp][q + j] = v; }
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const float* __restrict__ hbuf, float clamp_scale,
                       const uint8_t* __restrict__ e8p, float* __restrict__ y, int p_off) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 600
    __shared__ __align__(16) __half xs[4096];
    __shared__ __align__(16) uint32_t tb[1024];
    __shared__ float sc[32];
    __shared__ float part[8][8];
    const int idx = (int)blockIdx.y + p_off, p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int ch = warp; ch < 32; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * 4096 + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        put_chunk(v, ch, lane, xs, sc);
    }
    build_table(d.c2, e8p, tb, threadIdx.x);
    __syncthreads();
    if (d.c2 == DC_E8P) w2_body<DC_E8P>(d, p, warp, lane, xs, sc, tb, part, y);
    else if (d.c2 == DC_MX) w2_body<DC_MX>(d, p, warp, lane, xs, sc, tb, part, y);
    else w2_body<DC_S3>(d, p, warp, lane, xs, sc, tb, part, y);
#endif
}
}  // namespace s60d

static bool launch_expert_pairs_f16(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                    ExpertScratch& sc, cudaStream_t st) {
    if (!g_expert_f16) return false;
    for (int p0 = 0; p0 < np && g_expert_mode != 2; p0 += 65535)
        s60d::k_expert_w1<<<dim3(4096 / (16 * s60d::NP), std::min(65535, np - p0)), 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h, p0);
    if (g_probe) g_probe("x_w1");
    for (int p0 = 0; p0 < np && g_expert_mode != 1; p0 += 65535)
        s60d::k_expert_w2<<<dim3(768 / (8 * s60d::NP), std::min(65535, np - p0)), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y, p0);
    if (g_probe) g_probe("x_w2");
    return true;
}
