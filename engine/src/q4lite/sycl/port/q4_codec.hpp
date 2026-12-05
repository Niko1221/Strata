// src/q4lite/q4_codec.hpp - the superblock codes of the Qwen4-35B-A3B routed experts, shared by the CPU reference (q4_moe_cpu.cpp) and the CUDA kernels (q4_moe.cu).
//
// A routed expert slab (Section 4 body, 16 KiB aligned) is the Ling-3.2-Air layout:  fp16 S_xd[I], then W_gu [2I, D] (gate rows 0..I-1, up rows I..2I-1) in gu_code,
// at dn_off W_dn [D, I] in dn_code.  Rows are contiguous runs of D/256 (or I/256) superblocks of 256 weights.
//
//   code 1  S1.5    58 B  = 6 B hdr + 52 B payload: base-3 ternary, 5 trits per byte (trit j of byte b = (b / 3^j) % 3 - 1, weights 5b .. 5b+4, the last 4 trits of the 260 unused)
//   code 2  S2_K    70 B  = 6 B hdr + 64 B: 2-bit, q = bits - 1.5
//   code 3  S3_K   102 B  = 6 B hdr + 96 B: 3-bit, q = bits - 3.5
//   code 4  S4_K   134 B  = 6 B hdr + 128 B: 4-bit, q = bits - 7.5
//   code 5  S5_K   166 B,  code 6  S6_K 198 B (q = bits - 15.5 / 31.5),  code 8  S8_K 262 B (int8 q)
//   code 7  S2_E8P  70 B  = 6 B hdr + 32 x u16 [ 8-bit codebook index (low byte) | 8-bit xor signs (high byte) ]: u16 number l covers the 8 weights 8l .. 8l+7,
//                         |q_j| = codebook[idx][j] (a 256 x 8 table of small non-negative integers, sq.e8p_tables of Section 1), sign of weight j = bit j of the sign byte (1 = negative)
//   header: fp16 D at byte 0, then 4 u8 sub-scales u[0..3] (one per 64 weights): the decoded weight is  q * (D * (u[g] / 255)).
//
// Both the CPU and the GPU decode to the same integers q (or half-integers for the 2..6-bit S_K) and form eff = D * (u / 255.0f) in float32.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q4_HD __host__ __device__
#else
#define Q4_HD
#endif

namespace strata::q4lite {

constexpr int kCodeS15 = 1, kCodeS2K = 2, kCodeS3K = 3, kCodeS4K = 4, kCodeS5K = 5, kCodeS6K = 6, kCodeE8P = 7, kCodeS8K = 8;
constexpr int kSbWeights = 256;

Q4_HD constexpr int sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 : 0;
}
Q4_HD constexpr bool code_supported(int code) { return sb_bytes(code) != 0; }
// q = byte - half for the unsigned-bit codes 2..6; codes 1, 7, 8 carry signed integers directly
Q4_HD constexpr float sk_half(int code) { return code == 2 ? 1.5f : code == 3 ? 3.5f : code == 4 ? 7.5f : code == 5 ? 15.5f : code == 6 ? 31.5f : 0.0f; }
Q4_HD constexpr bool code_signed(int code) { return code == 1 || code == 7 || code == 8; }

constexpr float kNorm128 = 0.08838834764831845f;

// expf with only +, -, *, fma and a bit-level scale: the same instruction sequence on the host and in the kernels (CUDA's expf and the C library's differ in the last bit now and then),
// so the CPU expert and the GPU experts agree bit for bit through the SwiGLU.  Cephes expf coefficients, about 1 ulp.
Q4_HD inline float q4_expf(float x) {
    if (!(x == x)) return x;
    if (x > 88.7228f) { union { uint32_t u; float f; } inf; inf.u = 0x7F800000u; return inf.f; }
    if (x < -87.3365f) return 0.0f;
    const float z = fmaf(x, 1.44269504088896341f, 0.5f);
    float n = floorf(z);
    float r = fmaf(-n, 0.693359375f, x);
    r = fmaf(-n, -2.12194440e-4f, r);
    float y = 1.9875691500E-4f;
    y = fmaf(y, r, 1.3981999507E-3f);
    y = fmaf(y, r, 8.3334519073E-3f);
    y = fmaf(y, r, 4.1665795894E-2f);
    y = fmaf(y, r, 1.6666665459E-1f);
    y = fmaf(y, r, 5.0000001201E-1f);
    const float rr = r * r;
    y = fmaf(y, rr, r);
    y = y + 1.0f;
    const int ni = static_cast<int>(n);
    union { uint32_t u; float f; } sc;
    sc.u = static_cast<uint32_t>(ni + 127) << 23;
    return y * sc.f;
}
Q4_HD inline float q4_silu(float x) { return x / (1.0f + q4_expf(-x)); }
// SwiGLU as the model has it (hidden_act silu): silu(g) * u; lim > 0 selects Ling's clamped forms (kept for the Ling-layout experts of other models)
Q4_HD inline float q4_swiglu(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(q4_silu(g), lim) : q4_silu(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return q4_silu(g) * u;
}

// The 256 x 8 E8P magnitude codebook (what Section 1 stores as sq.e8p_tables), built exactly as _build_e8p_codebook_256 of the Ling hand-off pack golden does.
inline void build_e8p_codebook(uint8_t out[2048]) {
    int n = 0;
    auto put = [&](const int (&v)[8]) {
        for (int j = 0; j < 8; ++j) out[n * 8 + j] = static_cast<uint8_t>(v[j]);
        ++n;
    };
    { const int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 2; v[b] = 2; put(v); }
    { const int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 4; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = 2; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; put(v); }
    for (int a = 0; a < 8; ++a)   // 6 twos, 2 zeros: itertools.combinations(range(8), 6) order
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d)
                    for (int e = d + 1; e < 8; ++e)
                        for (int f = e + 1; f < 8; ++f) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; v[b] = 3; put(v); }
    for (int p4 = 0; p4 < 8; ++p4) {   // one 4, two 2s: the combinations of the remaining 7 positions whose (p4 + a + b) is even
        int rem[7], k = 0;
        for (int i = 0; i < 8; ++i)
            if (i != p4) rem[k++] = i;
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                if (((p4 + rem[i] + rem[j]) % 2) == 0) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2; put(v); }
    }
}

}  // namespace strata::q4lite
