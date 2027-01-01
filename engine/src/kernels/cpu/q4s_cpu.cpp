// src/kernels/cpu/q4s_cpu.cpp - the Q4S (.strata v1.1/v1.2 Section 4: per-expert S_K codes + FWHT-128 float activations) expert rows of
// the CPU pool (native_expert.hpp q4s_gu_rows / q4s_down_rows / q4s_rotate_act), for the builds that compile the Qwen4 .strata route
// (STRATA_HAVE_Q4S: the q4_lite shape of the CUDA / HIP / SYCL engines; cmake/strata_geometry.cmake).  native_expert.cpp only hands a
// kNativeTypeQ4s layer to these functions.
//
// Baseline ISA: the CPU check, the tables, the token batching, and the NEON (arm64) and scalar tiers.  The wider x86 tiers are their own
// files (q4s_cpu_kern.hpp): AVX2 + FMA + F16C in q4s_avx2.cpp, AVX-512 in q4lite's q4_moe_cpu_rdna23_avx512.cpp, each compiled with
// its ISA on every compiler (GCC, Clang, MSVC, clang-cl, icx) and called only after the check below.  Every tier is
// q4_moe_cpu.cpp's scalar expert (dot_row + q4_swiglu) bit for bit; contraction is off for all of these files (q4s_layout_cpu_test).
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"
#include "q4s_cpu_kern.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define STRATA_Q4S_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#endif
#else
#define STRATA_Q4S_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define STRATA_Q4S_HAVE_NEON 1
#else
#define STRATA_Q4S_HAVE_NEON 0
#endif

namespace strata::kernels::cpu {

namespace {

std::atomic<bool> use_short_rows{false};

#if STRATA_Q4S_HAVE_NEON
#include "q4s_unpack.inl"
#endif

inline float q4s_div255_exact(uint32_t u) {
    const float uf = static_cast<float>(u);
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fmaf(-q, 255.0f, uf);
    return std::fmaf(r, rcp, q);
}

const strata::q4lite::cpu::Rdna23Tables& q4s_tables() {
    static const strata::q4lite::cpu::Rdna23Tables t = [] {
        strata::q4lite::cpu::Rdna23Tables tbl{};
        for (uint32_t u = 0; u < 256; ++u) tbl.div255[u] = q4s_div255_exact(u);
        const uint8_t* tab = strata::q4lite::cpu::e8p_table();
        for (int i = 0; i < 256; ++i) {
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) v |= static_cast<uint64_t>(tab[i * 8 + j]) << (8 * j);
            tbl.e8p_u64[i] = v;
        }
        for (int b = 0; b < 256; ++b) {
            uint64_t v = 0;
            if (b < 243) {
                int x = b;
                for (int j = 0; j < 5; ++j) {
                    const uint8_t tr = static_cast<uint8_t>((x % 3) - 1);
                    v |= static_cast<uint64_t>(tr) << (8 * j);
                    x /= 3;
                }
            }
            tbl.s15_u64[b] = v;
        }
        return tbl;
    }();
    return t;
}

#if STRATA_Q4S_X86
// AVX-512 F / BW / DQ / VL / VNNI and the OS saving the ZMM state: what q4lite's own pool asks for (rdna23_avx512_supported), read
// with cpuid as expert_layout.cpp does (no __builtin_cpu_supports: MSVC has none, and icpx's SYCL device pass refuses it).
bool q4s_avx512_cpu() {
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return false;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u)) return false;   // OSXSAVE
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if (!os_saves_avx512_state(xcr0)) return false;
    cpuid(7, 0);
    const unsigned ebx = r[1], ecx = r[2];
    // F (16), DQ (17), BW (30), VL (31); VNNI (ecx 11)
    return ((ebx >> 16) & 1u) && ((ebx >> 17) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u);
}
#endif

// 3 = AVX-512, 2 = AVX2+FMA+F16C, 1 = NEON, 0 = scalar (all 0-ULP bit-exact to q4_moe_cpu.cpp::dot_row).  STRATA_FORCE_AVX2=1 and
// STRATA_FORCE_ISA cap it as they cap the other expert rows (cpu_isa_cap, cpu_avx2_ok).
int q4s_active_isa() {
    static const int isa = [] {
#if STRATA_Q4S_X86
        const char* f2 = std::getenv("STRATA_FORCE_AVX2");
        if (cpu_isa_cap() >= 3 && (f2 == nullptr || f2[0] != '1') && q4s_avx512_cpu()) return 3;
        if (cpu_avx2_ok()) return 2;
#endif
#if STRATA_Q4S_HAVE_NEON
        return 1;
#endif
        return 0;
    }();
    return isa;
}

#if STRATA_Q4S_HAVE_NEON
void q4s_transpose_vec_scalar(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 8; ++j) d[j * 32 + l] = s[8 * l + j];
    }
}

void q4s_neon_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                       const float* const* x_t_ptrs, int nt, const strata::q4lite::cpu::Rdna23Tables& tab,
                       const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    const int sbb = strata::q4lite::sb_bytes(code);
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    const float half = strata::q4lite::sk_half(code);
    const bool has_half = (half != 0.0f);
    const float32x4_t vhalf = vdupq_n_f32(half);

    alignas(16) int32_t qt[8][32];
    float32x4_t acc[16][8];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < 8; ++k) acc[t][k] = vdupq_n_f32(0.0f);
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * sbb;
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = strata::q4lite::cpu::half_to_float(dh);
            const float32x4_t eff[4] = {
                vdupq_n_f32(D * tab.div255[blk[2]]),
                vdupq_n_f32(D * tab.div255[blk[3]]),
                vdupq_n_f32(D * tab.div255[blk[4]]),
                vdupq_n_f32(D * tab.div255[blk[5]]),
            };
            q4s_unpack_sb_transposed(code, blk + 6, tab, e8p, qt);
            float32x4_t qf[8][8];
            for (int k = 0; k < 8; ++k) {
                for (int j = 0; j < 8; ++j) {
                    float32x4_t v = vcvtq_f32_s32(vld1q_s32(&qt[j][k * 4]));
                    if (has_half) v = vsubq_f32(v, vhalf);
                    qf[k][j] = v;
                }
            }
            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int k = 0; k < 8; ++k) {
                    float32x4_t s = vdupq_n_f32(0.0f);
                    for (int j = 0; j < 8; ++j) s = vfmaq_f32(s, qf[k][j], vld1q_f32(xt + j * 32 + k * 4));
                    acc[t][k] = vfmaq_f32(acc[t][k], eff[k >> 1], s);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            float32x4_t v16[4];
            for (int k = 0; k < 4; ++k) v16[k] = vaddq_f32(acc[t][k], acc[t][k + 4]);
            float32x4_t v8_0 = vaddq_f32(v16[0], v16[2]);
            float32x4_t v8_1 = vaddq_f32(v16[1], v16[3]);
            float32x4_t v4 = vaddq_f32(v8_0, v8_1);
            alignas(16) float tmp[4];
            vst1q_f32(tmp, v4);
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = (tmp[0] + tmp[2]) + (tmp[1] + tmp[3]);
        }
    }
}
#endif  // STRATA_Q4S_HAVE_NEON

float* q4s_tl_aligned_xt(size_t floats) {
    thread_local std::vector<float> raw;
    if (raw.size() < floats + 16) raw.resize(floats + 16);
    uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
    p = (p + 63ull) & ~63ull;
    return reinterpret_cast<float*>(p);
}

void q4s_dot_rows_batch(int code, const uint8_t* wbase, int r0, int r1, int K,
                        const float* const* x_ptrs, const float* const* x_t_ptrs, int nt, int isa,
                        float* out_base, int out_stride, int out_row_base) {
    const int nsb = K >> 8;
#if STRATA_Q4S_X86
    if (isa == 3) {
        strata::q4lite::cpu::r23_avx512_dot_rows(code, wbase, r0, r1, nsb, x_t_ptrs, nt, q4s_tables(), nullptr,
                                                 out_base, out_stride, out_row_base);
        return;
    }
    if (isa == 2) {
        q4s::avx2_dot_rows(code, strata::q4lite::sb_bytes(code), strata::q4lite::sk_half(code), wbase, r0, r1, nsb, x_t_ptrs, nt,
                           q4s_tables(), strata::q4lite::cpu::e8p_table(), out_base, out_stride, out_row_base,
                           use_short_rows.load(std::memory_order_relaxed));
        return;
    }
#endif
#if STRATA_Q4S_HAVE_NEON
    if (isa == 1) {
        q4s_neon_dot_rows(code, wbase, r0, r1, nsb, x_t_ptrs, nt, q4s_tables(), strata::q4lite::cpu::e8p_table(), out_base,
                          out_stride, out_row_base);
        return;
    }
#endif
    (void) x_t_ptrs;
    (void) isa;
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(strata::q4lite::sb_bytes(code));
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t)
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] =
                strata::q4lite::cpu::dot_row(code, row, K, x_ptrs[t], nullptr);
    }
}

void q4s_transpose_batch(const void* const* act_ptrs, int t0, int bnt, int K, int isa,
                         const float** x_ptrs, const float** x_t_ptrs) {
    float* xt_buf = isa != 0 ? q4s_tl_aligned_xt(static_cast<size_t>(bnt) * static_cast<size_t>(K)) : nullptr;
    for (int t = 0; t < bnt; ++t) {
        x_ptrs[t] = static_cast<const float*>(act_ptrs[t0 + t]);
        if (isa != 0) {
            float* dst = xt_buf + static_cast<size_t>(t) * static_cast<size_t>(K);
#if STRATA_Q4S_X86
            if (isa == 3) strata::q4lite::cpu::r23_avx512_transpose_vec(x_ptrs[t], K, dst);
            else if (isa == 2) q4s::avx2_transpose_vec(x_ptrs[t], K, dst);
#endif
#if STRATA_Q4S_HAVE_NEON
            if (isa == 1) q4s_transpose_vec_scalar(x_ptrs[t], K, dst);
#endif
            x_t_ptrs[t] = dst;
        } else {
            x_t_ptrs[t] = nullptr;
        }
    }
}

}  // namespace

void q4s_use_short_rows(bool enabled) {
    use_short_rows.store(enabled, std::memory_order_relaxed);
}

const char* q4s_cpu_isa_name() {
    switch (q4s_active_isa()) {
    case 3: return "AVX-512";
    case 2: return "AVX2+FMA+F16C";
    case 1: return "NEON";
    default: return "scalar";
    }
}

void q4s_rotate_act(const float* x, float* dst, int64_t n) {
    strata::q4lite::cpu::fwht128(x, dst, (int) n);
}

void q4s_gu_rows(const NativeFmt& f, const strata::core::Q4sBlobHeader& hdr, const uint8_t* body,
                 const void* const* act_rot, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r1 <= r0) return;
    const int D = (int) f.n_embd, I = (int) f.n_ff;
    const uint8_t* w_gu = body + hdr.gu_off;
    const bool has_sxd = (hdr.flags & strata::core::kQ4sFlagHasSxd) != 0 && hdr.sxd_off >= 0;
    const uint8_t* sxd = has_sxd ? (body + hdr.sxd_off) : nullptr;
    const int isa = q4s_active_isa();

    alignas(64) float g_buf[16 * 64];
    alignas(64) float u_buf[16 * 64];

    for (int t0 = 0; t0 < nt; t0 += 16) {
        const int bnt = (std::min)(16, nt - t0);
        const float* x_ptrs[16];
        const float* x_t_ptrs[16];
        q4s_transpose_batch(act_rot, t0, bnt, D, isa, x_ptrs, x_t_ptrs);

        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int c1 = (std::min)(r1, c0 + 64);
            const int nrows = c1 - c0;
            q4s_dot_rows_batch(hdr.gu_code, w_gu, c0, c1, D, x_ptrs, x_t_ptrs, bnt, isa, g_buf, nrows, c0);
            q4s_dot_rows_batch(hdr.gu_code, w_gu, I + c0, I + c1, D, x_ptrs, x_t_ptrs, bnt, isa, u_buf, nrows, I + c0);
            for (int t = 0; t < bnt; ++t) {
                float* dst = ff[t0 + t];
                const float* gt = g_buf + static_cast<size_t>(t) * nrows;
                const float* ut = u_buf + static_cast<size_t>(t) * nrows;
                if (has_sxd) {
                    for (int r = c0; r < c1; ++r) {
                        const uint16_t h16 = static_cast<uint16_t>(sxd[2 * r] | (sxd[2 * r + 1] << 8));
                        dst[r] = strata::q4lite::q4_swiglu(gt[r - c0], ut[r - c0], 0.0f, 0) /
                                 strata::q4lite::cpu::half_to_float(h16);
                    }
                } else {
                    for (int r = c0; r < c1; ++r)
                        dst[r] = strata::q4lite::q4_swiglu(gt[r - c0], ut[r - c0], 0.0f, 0);
                }
            }
        }
    }
}

void q4s_down_rows(const NativeFmt& f, const strata::core::Q4sBlobHeader& hdr, const uint8_t* body,
                   const void* const* h_rot, int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r1 <= r0) return;
    const int I = (int) f.n_ff;
    const uint8_t* w_dn = body + hdr.dn_off;
    const int isa = q4s_active_isa();

    alignas(64) float o_buf[16 * 64];

    for (int t0 = 0; t0 < nt; t0 += 16) {
        const int bnt = (std::min)(16, nt - t0);
        const float* x_ptrs[16];
        const float* x_t_ptrs[16];
        q4s_transpose_batch(h_rot, t0, bnt, I, isa, x_ptrs, x_t_ptrs);

        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int c1 = (std::min)(r1, c0 + 64);
            const int nrows = c1 - c0;
            q4s_dot_rows_batch(hdr.dn_code, w_dn, c0, c1, I, x_ptrs, x_t_ptrs, bnt, isa, o_buf, nrows, c0);
            for (int t = 0; t < bnt; ++t)
                std::memcpy(out[t0 + t] + c0, o_buf + static_cast<size_t>(t) * nrows,
                            static_cast<size_t>(nrows) * sizeof(float));
        }
    }
}

}  // namespace strata::kernels::cpu
