// src/kernels/cpu/expert_scalar.cpp - the Q2_0 scalar oracle (P0.T2, issue #7295), DELIBERATELY NOT compiled
// with `/arch:AVX512` - unlike src/kernels/cpu/expert.cpp, which this file used to share with it.
//
// Why it moved. `cpu_require_expert_support()` exits at startup when the CPU lacks AVX512-VNNI/VBMI, so nothing
// else in expert.cpp carries its own runtime feature check - including `act_quant_q8_1`, whose production path
// is hand-written `_mm512_*` intrinsics with no branch to anything else. `s2_expert_scalar` used to call that
// same `act_quant_q8_1` whenever `quant_acts` was true. So the "fallback" was calling unconditional AVX-512 the
// moment anyone tried to use it as one - a CPU without AVX-512 hit an illegal instruction on the very first
// activation it quantized. cpu.cmake already says why, in the comment above STRATA_BUILD_TESTS's AVX-512 flag:
// "a TU compiled WITH /arch:AVX512 may use AVX-512 in ANY of its code... the scalar fallback and the test
// drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with worse opt-out."
// `s2_expert_scalar` had quietly violated that from the day the AVX-512 intrinsics were added to
// `act_quant_q8_1`, and nothing caught it because every test that calls it skips itself first when
// `!cpu_features().usable()` - so the scalar path had never actually been exercised on such hardware before
// STRATA_UNSAFE_SCALAR_EXPERTS=1 (pool.cpp) tried to use it for real, on a CPU without AVX-512, to decode.
//
// `act_quant_q8_1_scalar_fallback()` below is `act_quant_q8_1`'s own original scalar loop, unchanged: the code
// that sat dead (unreachable, after the AVX-512 block's `return`) in expert.cpp with the comment "same
// operations per element as the scalar loop below... so the result is bitwise the scalar one" - i.e. the
// AVX-512 kernel's own author already proved this exact algorithm bitwise-matches it. `expert_parity.cpp` asks
// for `s2_expert_scalar(..., quant_acts=true)` to be within 3e-3 relative of the real kernel on the SAME
// activations (P2.S3); that bound depends on this being that exact algorithm, not a different "equivalent" one.
// It is exported (not file-local) so the production `act_quant_q8_1` can also call it, under
// `expert_scalar_fallback_enabled()`: every caller of `act_quant_q8_1` gets a working fallback for free,
// including expert_source.cpp's per-layer activation quantization, which runs before any expert job exists -
// `s2_expert_scalar_q` alone cannot fix that call site, since it never goes through the pool at all.
#include "strata/kernels/cpu/expert.hpp"

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {

/// `act_quant_q8_1`'s activation quantizer, the pure-scalar form: round half away from zero, clamp to +-127.
/// No SIMD intent at all, so there is nothing here for `/arch:AVX512` to misuse even if this TU had it set.
/// Exported (expert.hpp) so the production `act_quant_q8_1` in expert.cpp can call it too.
void act_quant_q8_1_scalar_fallback(const float* x, int n, ActQ& a) {
    a.nchunks = n / QKA;
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        float amax = 0.f;
        for (int j = 0; j < QKA; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        int32_t sum = 0;
        int8_t* q = a.q + k * QKA;
        for (int j = 0; j < QKA; ++j) {
            const float t = xb[j] * inv;
            const float r = t + (t >= 0.f ? 0.5f : -0.5f);
            int v = (int) r;
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            q[j] = (int8_t) v;
            sum += v;
        }
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
}

namespace {

/// fp16 -> fp32. Copied from expert.cpp's own `h2f` (not shared: that one lives in the AVX-512 TU, and this
/// file must not depend on anything compiled there).
inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

}  // namespace

void s2_expert_scalar(const uint8_t* blob, const float* x_in, float* out, bool quant_acts) {
    // BOTH STAGES, which is what `quant_acts` promises and what `bench/micro/cpu_s2.cpp` does NOT do.
    //
    // The original's comment says the oracle "consume[s] the SAME INT8 activation values the VNNI path uses,
    // at both stages", but its code quantizes only the INTERMEDIATE - the gate/up projections still see raw
    // f32 `x`.  Feeding it an already-quantized input (which is what the engine does) makes the two coincide
    // and hides the discrepancy entirely; feeding it a raw f32 input makes the comparison one between two
    // DIFFERENT computations, and the gap measured here was 1.19e-02 - three times P2.S3's tolerance, and
    // read as a kernel bug when it was a fixture bug.
    float xq[H];
    const float* x = x_in;
    if (quant_acts) {
        ActQ a1;
        act_quant_q8_1_scalar_fallback(x_in, H, a1);
        for (int i = 0; i < H; ++i) xq[i] = a1.scale[i / QKA] * (float) a1.q[i];
        x = xq;
    }
    float ff[FF];
    for (int r = 0; r < FF; ++r) {
        const uint8_t* gc = blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU;
        const uint8_t* gs = blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2;
        const uint8_t* uc = blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU;
        const uint8_t* us = blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2;
        float sg = 0.f, su = 0.f;
        for (int b = 0; b < SC_GU; ++b) {
            const float dg = h2f(gs + 2 * b), du = h2f(us + 2 * b);
            for (int j = 0; j < QK; ++j) {
                const int o = b * QK + j;
                sg += (float) (((gc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * dg * x[o];
                su += (float) (((uc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * du * x[o];
            }
        }
        ff[r] = (sg / (1.f + std::exp(-sg))) * su;
    }
    if (quant_acts) {
        // Replace the exact intermediate with the INT8 values the VNNI path actually sees, so the two differ
        // only by FP32 evaluation order.
        ActQ a2;
        act_quant_q8_1_scalar_fallback(ff, FF, a2);
        for (int i = 0; i < FF; ++i) ff[i] = a2.scale[i / QKA] * (float) a2.q[i];
    }
    for (int r = 0; r < H; ++r) {
        const uint8_t* dc = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* ds = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        float acc = 0.f;
        for (int b = 0; b < SC_D; ++b) {
            const float d = h2f(ds + 2 * b);
            for (int j = 0; j < QK; ++j)
                acc += (float) (((dc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d * ff[b * QK + j];
        }
        out[r] = acc;
    }
}

void s2_expert_scalar_q(const uint8_t* blob, const ActQ& a1, float* out) {
    float xq[H];
    for (int i = 0; i < H; ++i) xq[i] = a1.scale[i / QKA] * (float) a1.q[i];
    s2_expert_scalar(blob, xq, out, /*quant_acts=*/true);
}

}  // namespace strata::kernels::cpu
