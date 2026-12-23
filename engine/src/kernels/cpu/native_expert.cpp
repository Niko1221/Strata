// Native (GGUF-form) experts: ggml activation quantizers and format-specific CPU row kernels.
// Default keeps the existing dispatch. WindowInvariant preserves that dispatch's single-token arithmetic
// while retaining shared weight decoding where the grouped kernel gives the same result.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/quant/dot_x4_policy.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include "strata/kernels/cpu/bf16_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/row_prefetch.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"

// The weight types' dot products, the activation quantizers and the row geometry: the Strata quant layer (STRATA_OWN_CPU_QUANT, the default build, no
// ggml-cpu in the pool) or, as before, ggml-cpu's type traits (pool_quant.hpp).
#include "strata/kernels/cpu/pool_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels::cpu {
namespace {

using namespace pq;   // Tr, traits(), row_size_of(), blck_size_of(), flavour_*(), layer_init(), kTQ8_0 ... (pool_quant.hpp)

// Do the trellis rows take Strata's own kernels (tq_cpu.hpp)?  Always, unless STRATA_NO_TQ_KERNELS=1 asks for ggml-cpu's
// vec_dot AND this ggml has the type (the agentionai fork; an upstream ggml does not, and must never be asked about it).
bool tq_rows_own(int type) {
    if (!tq_supported(type)) return false;
    if (tq_kernels_enabled()) return true;
#if defined(STRATA_OWN_CPU_QUANT)
    return !traits(type).has_dot();   // the layer has no trellis dot: always the trellis kernels' own rows
#else
    return type >= (int) GGML_TYPE_COUNT || !traits(type).has_dot();
#endif
}

// Window-invariant arithmetic (NativeArithmetic::WindowInvariant): the reference rows below reproduce ggml-cpu's one-token dot bit for bit
// only if that ggml was built to sum the same way (contraction of the scalar tail into an FMA, for one, depends on the build). So each
// reference is checked once against the linked ggml on synthetic blocks, odd block counts included, and a mismatch sends the invariant
// path to ggml's own one-token dot per token (slower, never different).
bool iq4nl_reference_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTIq4nl);
        const Tr t8 = traits(kTQ8_0);
        if (!tr.has_dot() || !t8.has_from_float()) return false;
        uint32_t seed = 4242u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (const int n : {64, 96, 160, 640}) {   // even and odd numbers of blocks: the odd one ends in the scalar tail
            constexpr int rows = 16;
            const size_t rb = row_size_of(kTIq4nl, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w((size_t) rows * rb), act(row_size_of(kTQ8_0, (int64_t) n));
            for (auto& b : w) b = (uint8_t) rnd();
            for (int r = 0; r < rows; ++r)
                for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
            std::vector<float> x((size_t) n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            t8.from_float(x.data(), act.data(), n);
            std::vector<float> got((size_t) rows), want((size_t) rows);
            const void* hp[1] = {act.data()};
            float* op[1] = {got.data()};
            iq4nl_reference_rows(w.data(), rb, n, hp, 1, op, 0, rows);
            for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) r], w.data() + (size_t) r * rb, act.data());
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=%d): its dot runs per token instead\n", n);
                return false;
            }
        }
        return true;
    }();
    return ok;
}

// The same check for the AVX-512 accumulation of IQ3_XXS / IQ3_S / IQ2_S gate/up rows (types 18, 21, 22), SwiGLU included.
bool iq512_reference_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float()) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb), act(row_size_of(kTQ8_K, n));
        uint32_t seed = 777u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < 2 * rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8.from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* fp[1] = {got.data()};
        iq512_reference_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, 1, fp, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tr.dot(n, &g, w.data() + (size_t) r * rb, act.data());
            tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, act.data());
            want[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
        }
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the window-invariant 512-bit rows of type %d differ from this ggml-cpu's dot: its dot runs per token instead\n", type);
    }
    memo[type] = ok;
    return ok;
}

// 0.2.5: the 512-bit exact rows (iq512x_rows) take one token of an IQ3_XXS / IQ3_S expert only if this build's ggml-cpu dot gives
// the same bits on synthetic blocks of that type (a ggml built for AVX-512 may carry another summation order): checked once a type.
bool x512_one_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float() && iq512x_supported(type)) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) rows * rb), act(row_size_of(kTQ8_K, n));
        uint32_t seed = 12345u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }   // d = ~0.1 (f16)
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8.from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* op[1] = {got.data()};
        iq512x_rows(type, w.data(), rb, n, ap, 1, op, 0, rows);
        for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) r], w.data() + (size_t) r * rb, act.data());
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the 512-bit exact one-token rows of type %d differ from this ggml-cpu's dot: not used\n", type);
    }
    memo[type] = ok;
    return ok;
}

// 0.2.12: the 512-bit Q5_0 down rows (q50_512_down_rows) take the type only if, on synthetic blocks (even and odd block counts, three tokens), they
// give the bits of ggml-cpu's dot on this build.
// The same check for the fused gate/up rows (iq512_fused_gu_rows) of an i-quant type: ggml-cpu's dot, SwiGLU included, bit for bit.
bool iq512f_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float() && iq512f_supported(type)) {
        constexpr int n = 2560, rows = 24, nt = 3;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb);
        uint32_t seed = 4711u + (uint32_t) type;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < 2 * rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
        std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(row_size_of(kTQ8_K, n)));
        const void* ap[nt];
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x(n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            t8.from_float(x.data(), act[(size_t) t].data(), n);
            ap[t] = act[(size_t) t].data();
        }
        std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
        float* fp[nt];
        for (int t = 0; t < nt; ++t) fp[t] = &got[(size_t) t * rows];
        iq512_fused_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, fp, 0, rows);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r) {
                float g = 0.f, u = 0.f;
                tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[t]);
                want[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
            }
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the fused 512-bit gate/up rows of type %d differ from this ggml-cpu's dot: not used\n", type);
    }
    memo[type] = ok;
    return ok;
}

bool q50_512_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTQ5_0);
        const Tr t8 = traits(kTQ8_0);
        if (!cpu_vnni_ok() || !tr.has_dot() || !t8.has_from_float()) return false;
        uint32_t seed = 31337u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (const int n : {96, 640}) {
            constexpr int rows = 16, nt = 3;
            const size_t rb = row_size_of(kTQ5_0, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w((size_t) rows * rb);
            for (auto& b : w) b = (uint8_t) rnd();
            for (int r = 0; r < rows; ++r)
                for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
            std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(row_size_of(kTQ8_0, n)));
            const void* hp[nt];
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
                t8.from_float(x.data(), act[(size_t) t].data(), n);
                hp[t] = act[(size_t) t].data();
            }
            std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
            float* gp[nt];
            for (int t = 0; t < nt; ++t) gp[t] = &got[(size_t) t * rows];
            q50_512_down_rows(w.data(), rb, n, hp, nt, gp, 0, rows);
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, hp[t]);
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the 512-bit Q5_0 down rows differ from this ggml-cpu's dot: not used\n");
                return false;
            }
        }
        return true;
    }();
    return ok;
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { layer_init(); });
}

// Padé [7/6] rational approximation of tanh(x): max error < 4e-5 on |x|<=5, exact +-1 for |x|>5, ~15x faster than libm std::tanh.
inline float fast_tanh_f32(float x) noexcept {
    if (x > 5.0f) return 1.0f;
    if (x < -5.0f) return -1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
    return num / den;
}

// BW-G: how many bytes ahead of the row being computed the row loops request the weights (row_prefetch.hpp).
int row_pf_setting() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 2048;
    }();
    return v;
}
int row_pf_prologue() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF_PRO");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 1;
    }();
    return v;
}

}  // namespace

int row_pf_bytes() noexcept { return row_pf_setting(); }
int row_pf_hint() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF_HINT");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 1;
    }();
    return v;
}

bool native_experts_available() noexcept { return true; }

// The "is this format handled by that kernel" questions, answered here and not next to the kernels: iq_avx512.cpp is
// compiled for AVX-512 and iq_avx2.cpp / kq_avx2.cpp for AVX2, and native_gu_rows asks these on every CPU before it
// has checked what the CPU can run.  A function in a wide-ISA file may use that ISA anywhere in its body, so an
// answer that is only a comparison must not come from one (#795).
bool iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22;
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

bool kq256_supported(int type) noexcept { return type == 12 || type == 14 || type == 7 || type == 8; }
bool kq512_supported(int type) noexcept { return type == 12 || type == 13 || type == 14 || type == 7 || type == 8; }
// STRATA_RDNA23's int8 CPU expert (kq_avx512.cpp i8_cpu_avx512_*): those kernels are compiled for AVX-512 F/BW/VL/DQ/VNNI/VBMI, so the CPU must
// have all of them (cpu_avx512_ok(); VNNI alone, as on a Cascade Lake with STRATA_VNNI_TIER=1, is not enough), and the answer comes from here,
// not from the wide-ISA file (#795)
bool i8_cpu_avx512_supported(int gu_type, int d_type) noexcept {
    return cpu_avx512_ok() &&
           (gu_type == 8 || gu_type == 12 || gu_type == 13 || gu_type == 14) &&
           (d_type == 8 || d_type == 12 || d_type == 13 || d_type == 14);
}

namespace {
// BW-4 (0.2.17): the AVX-512 VNNI rows of UD-Q4_K_XL's Q4_K gate/up and Q5_1 / Q8_0 down (kq_avx512.cpp) are the AVX2 contract's one-token dot bit for bit.  They are
// checked once per type against this build's dot (the quant layer's, or ggml-cpu's) on synthetic blocks - odd and even block counts, 1 to 13 tokens, the SwiGLU of the gate/up
// rows included - and a mismatch sends the type back to the per-token dot (slower, never different).  STRATA_NO_KQ512=1 never takes them.
// `direct` = the STRATA_RDNA23 rows (kq512_gu_rows / kq512_rows with direct): checked separately and only when they are used, so a mismatch
// there never takes the default rows away; the default rows (direct false) get the check they had before (Q4_K gate/up at 256 / 512 / 2560,
// Q5_1 / Q8_0 down at 32 / 96 / 640).
bool kq512_ok(int type, bool direct) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    const int key = type * 2 + (direct ? 1 : 0);
    if (const auto it = memo.find(key); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const bool kquant = type == 12 || type == 13 || type == 14;
    if (cpu_avx512_ok() && kq512_supported(type) && (direct || type == 12 || type == 7 || type == 8) && tr.has_dot()) {
        const Tr ta = traits(tr.vec_dot_type);
        if (ta.has_from_float()) {
            ok = true;
            const size_t bb = type_size_of(type);
            uint32_t seed = 90210u + (uint32_t) type;
            auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
            const std::vector<int> ns = kquant ? (direct ? std::vector<int>{256, 512, 2048, 2560} : std::vector<int>{256, 512, 2560})
                                               : std::vector<int>{32, 96, 640};
            const bool test_gu = direct ? (kquant || type == 8) : type == 12;   // before the merge: Q4_K gate/up, or the down rows
            const bool test_rows = direct || type != 12;
            for (const int n : ns) {
                if (!ok) break;
                constexpr int rows = 16, kT = 13;
                const size_t rb = row_size_of(type, (int64_t) n), nb = rb / bb;
                std::vector<uint8_t> w((size_t) 2 * rows * rb);
                for (auto& b : w) b = (uint8_t) rnd();
                for (int r = 0; r < 2 * rows; ++r)
                    for (size_t k = 0; k < nb; ++k) {
                        uint8_t* d = &w[(size_t) r * rb + k * bb];
                        if (type == 14) {
                            d[208] = 0x66; d[209] = 0x2e;   // Q6_K::d at byte 208 (ql[128]+qh[64]+scales[16])
                        } else {
                            d[0] = 0x66; d[1] = 0x2e;                       // d ~ 0.1 (f16)
                            if (type == 12 || type == 13 || type == 7) { d[2] = 0x66; d[3] = 0x2e; }   // dmin / m
                        }
                    }
                const size_t ab = row_size_of(tr.vec_dot_type, (int64_t) n);
                std::vector<uint8_t> act((size_t) kT * ab);
                const void* ap[kT];
                for (int t = 0; t < kT; ++t) {
                    std::vector<float> x((size_t) n);
                    for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f * (t % 3 == 0 ? 4.f : 1.f);
                    ta.from_float(x.data(), act.data() + (size_t) t * ab, n);
                    ap[t] = act.data() + (size_t) t * ab;
                }
                for (const int nt : {1, 2, 5, 7, 13}) {
                    std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
                    float* gp[kT];
                    for (int t = 0; t < nt; ++t) gp[t] = &got[(size_t) t * rows];
                    if (test_gu) {
                        kq512_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp, 0, rows, direct);
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < rows; ++r) {
                                float g = 0.f, u = 0.f;
                                tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                                tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[t]);
                                want[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
                            }
                        if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "strata: the AVX-512 gu rows of type %d differ from this build's dot (n=%d, %d tokens): its dot runs per token instead\n", type, n, nt);
                            ok = false;
                            break;
                        }
                    }
                    if (!test_rows) continue;
                    kq512_rows(type, w.data(), rb, n, ap, nt, gp, 0, rows, direct);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, ap[t]);
                    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "strata: the AVX-512 rows of type %d differ from this build's dot (n=%d, %d tokens): its dot runs per token instead\n", type, n, nt);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    memo[key] = ok;
    return ok;
}
}  // namespace

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    init_once();
    if (gu_type == kBf16Type && d_type == kBf16Type) {
        if ((n_embd % 16) != 0 || (n_ff % 16) != 0) {
            err = "native experts: BF16 expert geometry must be a multiple of 16";
            return false;
        }
        f.gu_type = kBf16Type;
        f.d_type = kBf16Type;
        f.gu_act = 0;
        f.d_act = 0;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.gu_row = (size_t) n_embd * 2;
        f.d_row = (size_t) n_ff * 2;
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = 2 * f.up_off;
        f.bytes = f.down_off + f.d_row * (size_t) n_embd;
        f.act_bytes = (size_t) n_embd * sizeof(float);
        f.h_bytes = (size_t) n_ff * sizeof(float);
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: BF16 activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
#if defined(STRATA_HAVE_Q4S)
    // Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activations): synthetic type id kNativeTypeQ4s (150),
    // bypassing ggml type tables (like tq_supported). Per-expert codes and offsets live in Q4sBlobHeader; the rows are
    // q4s_cpu.cpp's.
    if (gu_type == strata::core::kNativeTypeQ4s || d_type == strata::core::kNativeTypeQ4s) {
        if (gu_type != strata::core::kNativeTypeQ4s || d_type != strata::core::kNativeTypeQ4s) {
            err = "native experts: Q4S type 150 must be used for both gate/up and down";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) {
            err = "native experts: Q4S geometry must be multiples of 256";
            return false;
        }
        f = NativeFmt{};
        f.gu_type = strata::core::kNativeTypeQ4s;
        f.d_type = strata::core::kNativeTypeQ4s;
        f.gu_act = strata::core::kNativeTypeQ4s;
        f.d_act = strata::core::kNativeTypeQ4s;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.act_bytes = (size_t) n_embd * sizeof(float);
        f.h_bytes = (size_t) n_ff * sizeof(float);
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: Q4S float activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
#endif
    // The trellis types (Gyro, ggml types 144-146) are not in a ggml built from upstream (and an upstream ggml indexes its
    // type table by the id, so asking it about 144 reads past the table): their geometry and activation format (Q8_0)
    // are known here, and their rows run on tq_cpu.hpp.
    const bool tq_g = tq_supported(gu_type), tq_d = tq_supported(d_type);
    const Tr tg = tq_g ? Tr{} : traits(gu_type);
    const Tr td = tq_d ? Tr{} : traits(d_type);
    if ((!tq_g && !tg.has_dot()) || (!tq_d && !td.has_dot())) {
        err = "native experts: " STRATA_POOL_LIB " has no dot product for type " + std::to_string(!tq_g && !tg.has_dot() ? gu_type : d_type);
        return false;
    }
    const int vdt_g = tq_g ? kTQ8_0 : tg.vec_dot_type;
    const int vdt_d = tq_d ? kTQ8_0 : td.vec_dot_type;
    const Tr ag = traits(vdt_g);
    const Tr ad = traits(vdt_d);
    if (!ag.has_from_float() || !ad.has_from_float()) {
        err = "native experts: " STRATA_POOL_LIB " cannot quantize an activation for this layer";
        return false;
    }
    const int64_t b_g = tq_g ? kTqBlock : (int64_t) blck_size_of(gu_type);
    const int64_t b_d = tq_d ? kTqBlock : (int64_t) blck_size_of(d_type);
    const int64_t b_ag = (int64_t) blck_size_of(vdt_g);
    const int64_t b_ad = (int64_t) blck_size_of(vdt_d);
    if (n_embd <= 0 || n_ff <= 0 || b_g <= 0 || b_d <= 0 || b_ag <= 0 || b_ad <= 0 ||
        (n_embd % b_g) != 0 || (n_ff % b_d) != 0 || (n_embd % b_ag) != 0 || (n_ff % b_ad) != 0) {
        err = "native experts: expert geometry (" + std::to_string(n_embd) + "x" + std::to_string(n_ff) +
              ") is not whole blocks for types " + std::to_string(gu_type) + "/" + std::to_string(d_type) +
              " (block sizes " + std::to_string(b_g) + "/" + std::to_string(b_d) +
              "; check that the engine binary matches this model family)";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) vdt_g;
    f.d_act = (int) vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = tq_g ? (size_t) (n_embd / kTqBlock) * tq_block_bytes(gu_type) : row_size_of(gu_type, n_embd);
    f.d_row = tq_d ? (size_t) (n_ff / kTqBlock) * tq_block_bytes(d_type) : row_size_of(d_type, n_ff);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = 2 * f.up_off;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    // NVFP4 in any projection: one scale tail per blob; a mixed expert (e.g. NVFP4 gate/up + Q8_0 down) has 1.0 for
    // the other projection's scale (tools/iq_pack.py), so every path below multiplies by the tail unconditionally
    if (gu_type == kNvfp4Type || d_type == kNvfp4Type) {
        f.tail_off = f.bytes;
        f.bytes += kNvfp4Tail;
    }
    f.act_bytes = row_size_of(vdt_g, n_embd);
    f.h_bytes = row_size_of(vdt_d, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

namespace {
// Q8_K (the activations of every i-quant row): ggml-cpu's x86 quantizer is the scalar reference, ~3 us per token
// and layer on the host before the pool can start; q8k_quant_avx2 writes the same bytes.  cpu_avx2_ok() too:
// iq_avx2.cpp is compiled for AVX2 (an AVX-only CPU, or STRATA_FORCE_ISA=avx, keeps ggml's).  STRATA_NO_Q8K_AVX2=1:
// ggml's on any CPU.
bool q8k_avx2(int type) {
    static const bool on = cpu_avx2_ok() && std::getenv("STRATA_NO_Q8K_AVX2") == nullptr;
    return on && type == (int) kTQ8_K;
}
#if defined(STRATA_OWN_CPU_QUANT)
const sq::ActKernel* q8k_avx512_kernel() {
    static const sq::ActKernel* verified = []() -> const sq::ActKernel* {
        if (!cpu_avx512_ok() || std::getenv("STRATA_NO_Q8K_AVX2") != nullptr) return nullptr;
        const sq::ActKernel* k = sq::act_kernel(sq::Type::Q8_K, sq::Arith::Avx2);
        if (k == nullptr || k->isa != sq::Isa::Avx512) return nullptr;
        constexpr int n = 2048;
        std::vector<float> x(n);
        uint32_t seed = 0x51208u;
        for (int i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            x[(size_t) i] = ((float) ((int) (seed >> 8) % 2001) - 1000.f) * 0.001f;
        }
        std::vector<uint8_t> got(row_size_of(kTQ8_K, n)), want(row_size_of(kTQ8_K, n));
        k->fn(x.data(), got.data(), n);
        q8k_quant_avx2(x.data(), want.data(), n);
        return std::memcmp(got.data(), want.data(), got.size()) == 0 ? k : nullptr;
    }();
    return verified;
}
#endif
// the older CPUs' copy (iq_avx1.cpp): byte-identical like the AVX-2 one, and only where AVX2 is absent (same
// policy as STRATA_NO_IQ128 above; STRATA_NO_Q8K_AVX1=1 keeps ggml's scalar reference on those CPUs).
bool q8k_avx1(int type) {
    static const bool on = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_Q8K_AVX1") == nullptr;
    return on && type == (int) kTQ8_K;
}
}  // namespace

// STRATA_ACT_DUMP=<prefix> (research, off by default): the second moments of the vectors that enter the CPU experts, in the
// basis the experts use (after the Hadamard rotation of a folded layer): per layer the gate/up input (the token's hidden
// state, once per token) and the down input (the SwiGLU output, once per routed expert).  STRATA_ACT_DUMP_LAYERS=10,20 picks
// the layers (default none), STRATA_ACT_DUMP_COV=1 adds the full covariance.  Files <prefix>_L<l>_<gu|dn>.bin: int64 n,
// int64 count, double sum x^2 [n], (double sum x x^T [n*n]); rewritten every 2000 records and at exit.
namespace {
struct ActAcc {
    int64_t n = 0, count = 0;
    std::vector<double> sq, cov;
};
struct ActDump {
    bool on = false, cov = false;
    std::string prefix;
    std::vector<int> layers;
    std::map<std::pair<int, int>, ActAcc> acc;
    std::mutex mu;
    int64_t records = 0;
    ActDump() {
        const char* p = std::getenv("STRATA_ACT_DUMP");
        if (p == nullptr || *p == 0) return;
        prefix = p;
        cov = std::getenv("STRATA_ACT_DUMP_COV") != nullptr && std::atoi(std::getenv("STRATA_ACT_DUMP_COV")) != 0;
        if (const char* l = std::getenv("STRATA_ACT_DUMP_LAYERS")) {
            std::string s(l);
            size_t at = 0;
            while (at < s.size()) {
                layers.push_back(std::atoi(s.c_str() + at));
                const size_t c = s.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
        }
        on = !layers.empty();
        if (on) std::atexit([] { act_dump_flush(); });
    }
    static void act_dump_flush();
};
ActDump& act_dump() {
    static ActDump* d = new ActDump;   // never destroyed: the atexit flush must still find it
    return *d;
}
void ActDump::act_dump_flush() {
    ActDump& d = act_dump();
    std::lock_guard<std::mutex> lk(d.mu);
    for (auto& kv : d.acc) {
        const std::string path = d.prefix + "_L" + std::to_string(kv.first.first) + (kv.first.second ? "_dn.bin" : "_gu.bin");
        FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
        if (!f) continue;
        std::fwrite(&kv.second.n, 8, 1, f);
        std::fwrite(&kv.second.count, 8, 1, f);
        std::fwrite(kv.second.sq.data(), 8, kv.second.sq.size(), f);
        if (!kv.second.cov.empty()) std::fwrite(kv.second.cov.data(), 8, kv.second.cov.size(), f);
        std::fclose(f);
        std::rename((path + ".tmp").c_str(), path.c_str());
    }
}
void act_dump_record(int layer, int kind, const float* v, int64_t n) {
    ActDump& d = act_dump();
    if (std::find(d.layers.begin(), d.layers.end(), layer) == d.layers.end()) return;
    std::lock_guard<std::mutex> lk(d.mu);
    ActAcc& a = d.acc[{layer, kind}];
    if (a.n == 0) {
        a.n = n;
        a.sq.assign((size_t) n, 0.0);
        if (d.cov) a.cov.assign((size_t) n * (size_t) n, 0.0);
    }
    for (int64_t i = 0; i < n; ++i) a.sq[(size_t) i] += (double) v[i] * v[i];
    if (d.cov)
        for (int64_t i = 0; i < n; ++i) {
            double* row = a.cov.data() + (size_t) i * (size_t) n;
            const double vi = v[i];
            for (int64_t j = 0; j < n; ++j) row[j] += vi * v[j];
        }
    ++a.count;
    if (++d.records % (d.cov ? 400000 : 2000) == 0) {
        d.mu.unlock();
        ActDump::act_dump_flush();
        d.mu.lock();
    }
}
}  // namespace

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
#if defined(STRATA_HAVE_Q4S)
    if (f.gu_type == strata::core::kNativeTypeQ4s) {
        if (act_dump().on) act_dump_record(f.layer, 0, x, f.n_embd);
        q4s_rotate_act(x, static_cast<float*>(dst), f.n_embd);
        return;
    }
#endif
    if (f.had_gu) {   // Hadamard-folded gate/up: quantize H (s * x), never x itself (hadamard.hpp)
        thread_local std::vector<float> tmp;
        tmp.assign(x, x + f.n_embd);
        hadamard_rotate(tmp.data(), (int) f.n_embd, f.had_block, f.gu_signs);
        x = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 0, x, f.n_embd);
    if (f.gu_act == 0) { std::memcpy(dst, x, (size_t) f.n_embd * sizeof(float)); return; }
    if (f.gu_act == 8 && cpu_avx2_ok()) { q8_0_quant_avx2(x, dst, f.n_embd); return; }
#if defined(STRATA_OWN_CPU_QUANT)
    if (f.gu_act == (int) kTQ8_K && strata::core::rdna23_cpu_active()) {
        if (const auto* k = q8k_avx512_kernel()) { k->fn(x, dst, f.n_embd); return; }
    }
#endif
    if (q8k_avx2(f.gu_act)) { q8k_quant_avx2(x, dst, f.n_embd); return; }
    if (q8k_avx1(f.gu_act)) { q8k_quant_avx1(x, dst, f.n_embd); return; }
    traits(f.gu_act).from_float(x, dst, f.n_embd);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
#if defined(STRATA_HAVE_Q4S)
    if (f.d_type == strata::core::kNativeTypeQ4s) {
        if (act_dump().on) act_dump_record(f.layer, 1, h, f.n_ff);
        q4s_rotate_act(h, static_cast<float*>(dst), f.n_ff);
        return;
    }
#endif
    if (f.had_d) {
        thread_local std::vector<float> tmp;
        tmp.assign(h, h + f.n_ff);
        hadamard_rotate(tmp.data(), (int) f.n_ff, f.had_block, f.d_signs);
        h = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 1, h, f.n_ff);
    if (f.d_act == 0) { std::memcpy(dst, h, (size_t) f.n_ff * sizeof(float)); return; }
    if (f.d_act == 8 && cpu_avx2_ok()) { q8_0_quant_avx2(h, dst, f.n_ff); return; }
#if defined(STRATA_OWN_CPU_QUANT)
    if (f.d_act == (int) kTQ8_K && strata::core::rdna23_cpu_active()) {
        if (const auto* k = q8k_avx512_kernel()) { k->fn(h, dst, f.n_ff); return; }
    }
#endif
    if (q8k_avx2(f.d_act)) { q8k_quant_avx2(h, dst, f.n_ff); return; }
    if (q8k_avx1(f.d_act)) { q8k_quant_avx1(h, dst, f.n_ff); return; }
    traits(f.d_act).from_float(h, dst, f.n_ff);
}

int native_gu_mt_min(int gu_type) {
    // #152: from how many tokens the multi-token kernels run (ggml's vec_dot below that).  The default 2 is the
    // measured-fastest rule, but a token's expert rows then round differently alone than in a group, so greedy output
    // can depend on how many drafts a verify window held.  STRATA_IQ_MT_MIN=1 (opt-in, 0.1.30) uses the multi-token
    // kernels for every group: output independent of the drafting, at a measured -1..-3% decode on IQ3_S (AVX-512).
    static const char* env = std::getenv("STRATA_IQ_MT_MIN");
    static const int mt_min = env ? std::atoi(env) : 2;
    // IQ3_S where the AVX-2 kernel gathers its grid (cpu_gather_fast, unless STRATA_IQ256_GATHER=0) on a CPU without
    // AVX-512: there that kernel beats ggml's dot for ONE token too (14900KF P-core, an expert's gate/up rows: 0.34 ->
    // 0.19 ms; its E-cores, which keep the scalar decode: 0.71 -> 0.68), and in decode most CPU experts serve one token
    // of the window.  So IQ3_S takes it for every group, and those rows no longer depend on the drafting.  A machine-
    // wide rule, not a per-core one: every core rounds an expert the same.  Every probe here is in expert_layout.cpp
    // and cpu_avx2_ok() comes first, so no AVX2 code runs before the check.  STRATA_IQ_MT_MIN set keeps its rule.
    // Opt-in (STRATA_IQ3S_MT1=1): it changes a lone token's IQ3_S rounding on those CPUs, so the default stays 0.1.39's.
    static const bool iq3s_one = env == nullptr && std::getenv("STRATA_IQ3S_MT1") != nullptr && cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr &&
                                 !cpu_avx512_ok() && iq256_gather_setting() != 0 && cpu_gather_fast();
    return iq3s_one && gu_type == 21 ? 1 : mt_min;
}

template <NativeArithmetic Arithmetic>
void native_gu_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
#if defined(STRATA_HAVE_Q4S)
    if (f.gu_type == strata::core::kNativeTypeQ4s) {   // a blob with its 256-B Q4S header in front (q4s_cpu.cpp)
        strata::core::Q4sBlobHeader hdr{};
        std::memcpy(&hdr, blob, sizeof hdr);
        q4s_gu_rows(f, hdr, blob + strata::core::kQ4sHeaderBytes, act, nt, ff, r0, r1);
        return;
    }
#endif
    // the multi-token kernels decode the weights once for all tokens: 2.0-2.4x ggml-cpu at three tokens, no faster
    // at one (all are bound by the codebook lookups, ~5 GB/s per core), measured by native_expert_parity.  AVX-512
    // first, then the AVX-2 one (Zen 2/3, Intel 12th-14th gen).  STRATA_NO_IQ512 drops an AVX-512 CPU to the
    // AVX-2 kernel, STRATA_NO_IQ256 drops the AVX-2 kernel; ggml-cpu's single-token vec_dot is reached only with
    // both set (and on a CPU without AVX-512, STRATA_NO_IQ512 changes nothing).
    // 0.2.12 (PR 5120): AVX-512 F/DQ/BW/VL + VNNI is what iq_avx512.cpp runs on (its object holds no VBMI instruction); VBMI is not required.
    static const bool avx512 = cpu_vnni_ok() && std::getenv("STRATA_NO_IQ512") == nullptr;
    // STRATA_NO_IQ256 drops the AVX-2 kernel.  cpu_avx2_ok() is ALSO required: iq_avx2.cpp and kq_avx2.cpp
    // are compiled /arch:AVX2 and use AVX2 and FMA3, so calling them on a CPU without either is an
    // illegal instruction, not a slow path.  The gate sat next to `avx512` above, which does test
    // cpu_avx512_ok(), and that asymmetry is what let a pre-Haswell CPU reach iq256_gu_rows.
    // Without it this falls through to ggml-cpu's vec_dot below, which is compiled for whatever
    // baseline the build selected (AVX1 here) and covers the same types - IQ2_XXS and IQ2_S among
    // them.  That path loops over tokens itself, so it is correct for any `nt`, not just one.
    static const bool avx2 = cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr;
    // The older-CPU tier (STRATA_ISA_FLOOR=avx builds): without it every expert on such a CPU runs on ggml-cpu's
    // scalar _generic dots.  Only where AVX2 is absent, so a modern CPU's rounding never moves (and
    // STRATA_NO_IQ256=1 there still means ggml, as before).  iq_avx1.cpp is compiled for AVX and gated on
    // cpu_avx1_ok().  Measured on an E5-2470 v2 (iq_avx1_parity --bench): 1.2-3.1x ggml's dot from two tokens on,
    // at one token ggml's auto-vectorized generic loop matches the 128-bit kernel - so the same #152 mt_min rule
    // as the AVX-2 kernels, and STRATA_IQ_MT_MIN=1 takes the kernel for one token too (its rows are then
    // independent of the drafting: iq_avx1_parity checks every width bit for bit).
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_IQ128") == nullptr;
    // The exact rows are ggml-cpu's AVX2 single-token dot bit for bit, so they need ggml-cpu itself built for AVX2 and
    // not AVX-512 (ggml_cpu_has_*): a STRATA_ISA_FLOOR build runs ggml's AVX1/SSE dots, a native build on an AVX-512 CPU
    // run with STRATA_FORCE_AVX2=1 runs its AVX-512 one, and both round differently (#2215's guard).
    static const bool exact_one = [] {
        const char* v = std::getenv("STRATA_CPU_IQ_ALL_EXACT1");
        return v && v[0] == '1' && v[1] == 0 && flavour_avx2() && !flavour_avx512();
    }();
    // only where ggml's dot runs today (below the #152 multi-token rule): with STRATA_IQ_MT_MIN=1 a lone token keeps the
    // multi-token kernel, so a token's rows still do not depend on how many tokens share its expert
    if (exact_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && avx2 && !cpu_avx512_ok() &&
        (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22)) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "strata ab: GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1\n"); });
        iq256_gu_rows_exact_one(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1);
        return;
    }
    // 0.2.5 (AVX-512 CPUs where a gather is cheap: Intel Sapphire Rapids and later): ONE token of an IQ3_XXS / IQ3_S expert on the
    // 512-bit exact rows, ggml-cpu's single-token AVX2 dot bit for bit with the grid words gathered: 1.3x ggml's dot on a Xeon 8468
    // (x512_bench), the same output.  Where the multi-token rule (#152) already sends one token to the multi-token kernel
    // (STRATA_IQ_MT_MIN=1) that stays; STRATA_NO_IQ512X1=1 turns this off; the first use checks the bits against this ggml.
    static const bool x512_one = avx512 && iq512_gather_on() && std::getenv("STRATA_NO_IQ512X1") == nullptr;
    if (x512_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && f.tail_off == 0 && (f.gu_type == 18 || f.gu_type == 21) &&
        x512_one_ok(f.gu_type)) {
        const int n1 = (int) f.n_embd;
        float g[64], u[64];
        float* gp[1] = {g};
        float* up[1] = {u};
        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int c1 = std::min(r1, c0 + 64);
            iq512x_rows(f.gu_type, blob + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, gp, 0, c1 - c0);
            iq512x_rows(f.gu_type, blob + f.up_off + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, up, 0, c1 - c0);
            for (int r = c0; r < c1; ++r) ff[0][r] = (g[r - c0] / (1.f + std::exp(-g[r - c0]))) * u[r - c0];
        }
        return;
    }
    // 0.2.12: IQ4_XS on an AVX-512 CPU used to run on ggml-cpu's dot for every token (the 256-bit kernel below is AVX2-only).  The 512-bit rows sum
    // as that dot sums (the integer lanes, the f16 scale times y.d, eight float lanes, its hsum), so each token's row is ggml's bit for bit
    // at any number of tokens, checked once against this ggml.  STRATA_NO_IQ4XS512=1 keeps ggml's dot; STRATA_IQ4XS512_MIN=N: from N tokens on.
    static const bool iq4xs512 = avx512 && std::getenv("STRATA_NO_IQ4XS512") == nullptr;
    static const int iq4xs512_min = [] { const char* e = std::getenv("STRATA_IQ4XS512_MIN"); return e ? std::atoi(e) : 1; }();
    if (iq4xs512 && f.gu_type == 23 && nt >= iq4xs512_min && f.tail_off == 0 && iq512_reference_ok(23)) {
        iq512_reference_gu_rows(23, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // 0.2.12, OPT-IN (N): STRATA_IQ512_FUSED_MAX=M (default 0 = off) sums the gate and up rows of an IQ3_XXS / IQ3_S / IQ2_S expert (types
    // STRATA_IQ512_FUSED_TYPES, default 18,21,22) for 2..M tokens in ggml-cpu's order, in one pass over the activations (iq512_fused_gu_rows, checked
    // once against this ggml).  Each token's rows are then what ggml's one-token dot gives it, whatever the group, instead of the 16-lane sums of the
    // default rows: different rounding (N), measured 1.27-1.34x the default rows at 2-3 tokens on Zen 4 and a loss at one token (so one token keeps ggml's dot).
    static const int fused_max = [] { const char* e = std::getenv("STRATA_IQ512_FUSED_MAX"); return e ? std::atoi(e) : 0; }();
    if (fused_max >= 2 && avx512 && nt >= 2 && nt <= fused_max && f.tail_off == 0 && f.gu_type > 0 && f.gu_type < 32) {
        static const unsigned fused_types = [] {
            unsigned m = 0;
            const char* e = std::getenv("STRATA_IQ512_FUSED_TYPES");
            const std::string v = e != nullptr && e[0] != '\0' ? e : "18,21,22";
            size_t at = 0;
            while (at < v.size()) {
                const int t = std::atoi(v.c_str() + at);
                if (t > 0 && t < 32) m |= 1u << t;
                const size_t c = v.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
            return m;
        }();
        if (((fused_types >> f.gu_type) & 1u) && iq512f_supported(f.gu_type) && iq512f_ok(f.gu_type)) {
            iq512_fused_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    const int mt_min = native_gu_mt_min(f.gu_type);   // #152
    const bool singleton_iq = Arithmetic == NativeArithmetic::WindowInvariant && mt_min > 1;
    // Unsloth UD-Q4_K_XL's Q4_K gate/up: the multi-token kernel is bit-exact against ggml's per-token dot (any group
    // size, no #152 rule).  Opt-in, STRATA_KQ256=1: measured no faster in the engine (a window's expert groups hold
    // ~1.4 tokens and the weights stay in L1 across ggml's per-token calls; 1.01-1.13x in native_expert_parity).
    static const bool kq = [] { const char* v = std::getenv("STRATA_KQ256"); return cpu_avx2_ok() && v != nullptr && std::atoi(v) != 0; }();
    // BW-4 (0.2.17): on an AVX-512 VNNI CPU the same rows in 512-bit lanes (kq_avx512.cpp): the integer part of a Q4_K block on vpdpbusd / vpdpwssd, the weights decoded once per row
    // for every token of the group.  Bit-exact against the per-token dot (kq512_ok checks that on first use, per build); STRATA_NO_KQ512=1 never takes them, STRATA_KQ512_MIN=N: from N tokens on (default 8 = the prompt share's jobs; 1 under STRATA_RDNA23=1 on Zen 5 full-width AVX-512 VNNI).
    const bool rdna23_cpu = strata::core::rdna23_cpu_active();
    static const bool kq512 = cpu_avx512_ok() && std::getenv("STRATA_NO_KQ512") == nullptr;
    static const char* kq512_min_env = std::getenv("STRATA_KQ512_MIN");
    const int kq512_min = kq512_min_env ? std::atoi(kq512_min_env) : (rdna23_cpu ? 1 : 8);
    static const bool kq512_gu_ok = kq512 && kq512_ok(12, false);   // (checked once: the check takes a mutex, and this runs on every pool thread for every row range)
    const bool kq512_rdna_gu_ok = rdna23_cpu && kq512 && f.tail_off == 0 &&
        ((f.gu_type == 12 && kq512_ok(12, true)) || (f.gu_type == 13 && kq512_ok(13, true)) || (f.gu_type == 14 && kq512_ok(14, true)) ||
         (f.gu_type == 8 && (int) f.n_embd <= 4096 && kq512_ok(8, true)));
    if (((!rdna23_cpu && kq512_gu_ok && f.gu_type == 12) || kq512_rdna_gu_ok) &&
        nt >= kq512_min && (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1, rdna23_cpu);
        return;
    }
    // KQ matches the ggml AVX2/FMA dot; other builds keep their own singleton arithmetic.
    // Note: mixed experts (e.g. Q4_K/Q5_K gate/up + NVFP4 down) have tail_off != 0 with sg=su=1.0f.
    if (cpu_avx2_ok() && f.gu_type == 12 && nt == 1 &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {
        kq256_gu_t1_q4k(blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1,
                        f.situ, f.situ_beta, f.situ_linear_beta);
        return;
    }
    if (cpu_avx2_ok() && f.gu_type == 13 && nt == 1 &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {
        kq256_gu_t1_q5k(blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1,
                        f.situ, f.situ_beta, f.situ_linear_beta);
        return;
    }
    if (kq && (f.gu_type == 12 || f.gu_type == 14) && nt >= 2 &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {   // one token: ggml's own dot below (the same bits, less overhead)
        kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1,
                      f.situ, f.situ_beta, f.situ_linear_beta);
        return;
    }
    // The trellis types (TQ2_T / TQK6 / TQK7): Strata's own kernels (tq_cpu.hpp), for every group size - they decode
    // a block once for all the tokens and give each token the same bits whatever the group (no #152 rule needed).
    if (!f.situ && tq_rows_own(f.gu_type)) {
        tq_gu_rows(tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // A format with only an AVX-2 kernel (IQ4_XS, #415) takes it on AVX-2 CPUs only: an AVX-512 CPU keeps ggml-cpu for
    // it, as before (its rows would round differently).  Each kernel only for the formats it implements: falling
    // through an empty switch would leave ff unwritten instead of falling back to ggml-cpu.
    static const bool cpu512 = cpu_vnni_ok();
    if (!f.situ && nt >= mt_min && (iq512_supported(f.gu_type) || (!cpu512 && iq256_supported(f.gu_type)))) {
        if (singleton_iq) {
#if defined(__x86_64__) || defined(_M_X64)
            if (avx512 && flavour_avx2() &&
                (f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22) && iq512_reference_ok(f.gu_type)) {
                iq512_reference_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
            if (avx2 && flavour_avx2() && !flavour_avx512() && f.tail_off == 0 && iq256x_supported(f.gu_type)) {
                iq256x_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
#endif
            // Otherwise use the singleton dot below, keeping its row-major weight reuse across tokens.
        } else {
            if (avx512 && iq512_supported(f.gu_type)) {
                iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
            if (avx2 && iq256_supported(f.gu_type)) {
                iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
        }
    }
    if (!f.situ && !singleton_iq && avx1 && nt >= mt_min && iq128_supported(f.gu_type)) {
        iq128_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    // NVFP4: the per-expert global scales from the blob's tail (1 and 1 otherwise). s_down goes on the down output:
    // folded into up it left the hidden near 1e-5, whose Q8_0 block scale is an FP16 subnormal (expert error 2-12%)
    float sg = 1.f, su = 1.f;
    if (f.tail_off) {
        float tail[4];
        std::memcpy(tail, blob + f.tail_off, sizeof tail);
        sg = tail[0];
        su = tail[1];
    }
    // NVFP4 in 512-bit lanes: ggml's arithmetic, blocks decoded once per window; 1.8x at one token, 3.7x at seven
    // (nvfp4_avx512_parity). STRATA_NO_NVFP4_512 falls back to ggml-cpu.
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("STRATA_NO_NVFP4_512") == nullptr;
    if (f.gu_type == kNvfp4Type && !f.situ && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    // Without AVX-512: the same rows in 256-bit lanes, bit-equal to ggml-cpu's AVX2 dot below; 2.0-2.4x it at 4-8
    // tokens, 2x under DRAM load with 6 threads (nvfp4_avx512_parity). STRATA_NO_NVFP4_256 falls back to ggml-cpu.
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("STRATA_NO_NVFP4_256") == nullptr;
    if (f.gu_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        if (f.situ) nvfp4_256_gu_rows_situ(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su, f.situ_beta, f.situ_linear_beta);
        else nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    if (f.gu_type == kBf16Type) {
        if (cpu_avx2_ok() && bf16_256_fits(n)) {
            bf16_256_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, f.situ, f.situ_beta, f.situ_linear_beta);
            return;
        }
        auto bf16_f32 = [](uint16_t h) -> float {
            uint32_t u = (uint32_t) h << 16;
            float fv;
            std::memcpy(&fv, &u, sizeof fv);
            return fv;
        };
        for (int r = r0; r < r1; ++r) {
            const uint16_t* gr = (const uint16_t*) (blob + (size_t) r * f.gu_row);
            const uint16_t* ur = (const uint16_t*) (blob + f.up_off + (size_t) r * f.gu_row);
            for (int t = 0; t < nt; ++t) {
                const float* a = (const float*) act[t];
                float g = 0.f, u = 0.f;
                for (int k = 0; k < n; ++k) {
                    const float av = a[k];
                    g += bf16_f32(gr[k]) * av;
                    u += bf16_f32(ur[k]) * av;
                }
                if (f.situ) {
                    const float tg = f.situ_beta * std::tanh(g / f.situ_beta);
                    const float tu = f.situ_linear_beta > 0.f ? f.situ_linear_beta * std::tanh(u / f.situ_linear_beta) : u;
                    ff[t][r] = (tg / (1.f + std::exp(-g))) * tu;
                } else {
                    ff[t][r] = (g / (1.f + std::exp(-g))) * u;
                }
            }
        }
        return;
    }
    const Tr dot = traits(f.gu_type);
#if defined(STRATA_OWN_CPU_QUANT)
    static const int x4_mode = strata::quant::dot_x4_mode(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"));   // 0.2.23: on from 2 tokens, off for 1 (dot_x4_policy.hpp; #6552, #7075)
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || flavour_avx2()))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.gu_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    // BW-G: the weights a few rows ahead are requested while this row is computed (row_prefetch.hpp); the same bits
    const int pf_rows = row_pf_bytes() > 0 ? (int) ((size_t) (row_pf_bytes() + (int) f.gu_row - 1) / f.gu_row) : 0;
    const int pf_hint = row_pf_hint();
    if (pf_rows > 0 && row_pf_prologue() != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k) {
            row_prefetch_range(blob + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(blob + f.up_off + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
        }
    const float inv_beta = f.situ ? (1.0f / f.situ_beta) : 0.0f;
    const float inv_lb = (f.situ && f.situ_linear_beta > 0.f) ? (1.0f / f.situ_linear_beta) : 0.0f;
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr && !f.situ) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* gr = blob + (size_t) r * f.gu_row;
            const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
            if (pf_rows > 0 && r + pf_rows < r1) {
                const int pf_n = std::min(4, r1 - (r + pf_rows));
                row_prefetch_range(gr + (size_t) pf_rows * f.gu_row, (size_t) pf_n * f.gu_row, pf_hint);
                row_prefetch_range(ur + (size_t) pf_rows * f.gu_row, (size_t) pf_n * f.gu_row, pf_hint);
            }
            for (int t = 0; t < nt; ++t) {
                float g4[4], u4[4];
                x4->fn(n, g4, gr, f.gu_row, act[t]);
                x4->fn(n, u4, ur, f.gu_row, act[t]);
                for (int k = 0; k < 4; ++k) {
                    const float gs = g4[k] * sg;
                    const float us = u4[k] * su;
                    ff[t][r + k] = (gs / (1.f + std::exp(-gs))) * us;
                }
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        if (pf_rows > 0 && r + pf_rows < r1) {
            row_prefetch_range(gr + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(ur + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
        }
        for (int t = 0; t < nt; ++t) {
            // g and u are read back after both calls (so the up row's dot starts while the gate row's result is still on its way)
            // and each with its own 4-byte load: GCC on arm64 put them side by side and read both with one 8-byte ldp, a load
            // that the two dots' separate 4-byte stores cannot forward to, so every row pair stalled until the stores drained
            // (OWN-2N2: 2% of the Spark's gate/up time with the quant layer's 4-argument dot).  A volatile access is never
            // paired.  The same arithmetic, the same bits.
            float g = 0.f, u = 0.f;
            dot.dot(n, &g, gr, act[t]);
            dot.dot(n, &u, ur, act[t]);
#if defined(__aarch64__) || defined(_M_ARM64)
            const float gs = *static_cast<volatile const float*>(&g) * sg;
            const float us = *static_cast<volatile const float*>(&u) * su;
#else
            const float gs = g * sg;
            const float us = u * su;
#endif
            if (f.situ) {
                const float tg = f.situ_beta * fast_tanh_f32(gs * inv_beta);
                const float tu = f.situ_linear_beta > 0.f ? f.situ_linear_beta * fast_tanh_f32(us * inv_lb) : us;
                const float sig = 0.5f * (1.0f + fast_tanh_f32(0.5f * gs));
                ff[t][r] = (tg * sig) * tu;
            } else {
                ff[t][r] = (gs / (1.f + std::exp(-gs))) * us;
            }
        }
    }
}

template <NativeArithmetic Arithmetic>
void native_down_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
#if defined(STRATA_HAVE_Q4S)
    if (f.d_type == strata::core::kNativeTypeQ4s) {
        strata::core::Q4sBlobHeader hdr{};
        std::memcpy(&hdr, blob, sizeof hdr);
        q4s_down_rows(f, hdr, blob + strata::core::kQ4sHeaderBytes, hq, nt, out, r0, r1);
        return;
    }
#endif
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles and absolutises the weights once per
    // block instead of once per token; ggml-cpu's dot is single-token.  STRATA_NO_IQ4NL falls back to it.
    static const bool iq4nl_mt = std::getenv("STRATA_NO_IQ4NL") == nullptr;
    static const int mt_min = [] { const char* e = std::getenv("STRATA_IQ_MT_MIN"); return e ? std::atoi(e) : 2; }();
    static const bool kq = [] { const char* v = std::getenv("STRATA_KQ256"); return v == nullptr || std::atoi(v) != 0; }();
    // Both multi-token kernels below are /arch:AVX2 translation units (kq_avx2.cpp and iq_avx2.cpp),
    // so a CPU without AVX2 has to reach ggml-cpu's vec_dot instead - same reasoning as the gate/up
    // rows above, where `avx512` tested cpu_avx512_ok() and `avx2` did not.
    if (tq_rows_own(f.d_type)) {   // the trellis types, as in native_gu_rows
        tq_rows(tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    // BW-4: Q5_1 / Q8_0 (and under STRATA_RDNA23=1: Q4_K / Q5_K / Q6_K) down rows in AVX-512 VNNI lanes (kq_avx512.cpp), bit-exact (kq512_ok)
    const bool rdna23_cpu = strata::core::rdna23_cpu_active();
    static const bool kq512 = cpu_avx512_ok() && std::getenv("STRATA_NO_KQ512") == nullptr;
    static const char* kq512_min_env = std::getenv("STRATA_KQ512_MIN");
    const int kq512_min = kq512_min_env ? std::atoi(kq512_min_env) : (rdna23_cpu ? 1 : 8);
    static const bool kq512_q51_ok = kq512 && kq512_ok(7, false), kq512_q80_ok = kq512 && kq512_ok(8, false);   // (checked once, see native_gu_rows)
    const bool kq512_rdna_d_ok = rdna23_cpu && kq512 && f.tail_off == 0 &&
        ((f.d_type == 7 && kq512_ok(7, true)) || (f.d_type == 8 && kq512_ok(8, true)) ||
         (f.d_type == 12 && (int) f.n_ff <= 4096 && kq512_ok(12, true)) ||
         (f.d_type == 13 && kq512_ok(13, true)) || (f.d_type == 14 && kq512_ok(14, true)));
    if (((!rdna23_cpu && ((f.d_type == 7 && kq512_q51_ok) || (f.d_type == 8 && kq512_q80_ok))) || kq512_rdna_d_ok) &&
        nt >= kq512_min && (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1, rdna23_cpu);
        return;
    }
    if (cpu_avx2_ok() && f.d_type == 6 && nt == 1 && f.n_ff <= 256 * 32 &&
        (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq256_down_t1_q5_0(blob + f.down_off, f.d_row, (int) f.n_ff, hq[0], out[0], r0, r1);
        return;
    }
    if (cpu_avx2_ok() && f.d_type == 8 && nt == 1 && f.n_ff <= 256 * 32 &&
        (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq256_down_t1_q8_0(blob + f.down_off, f.d_row, (int) f.n_ff, hq[0], out[0], r0, r1);
        return;
    }
    if (cpu_avx2_ok() && f.d_type == 12 && nt == 1 &&
        (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq256_down_t1_q4k(blob + f.down_off, f.d_row, (int) f.n_ff, hq[0], out[0], r0, r1);
        return;
    }
    if (cpu_avx2_ok() && f.d_type == 14 && nt == 1 &&
        (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq256_down_t1_q6k(blob + f.down_off, f.d_row, (int) f.n_ff, hq[0], out[0], r0, r1);
        return;
    }
    if (cpu_avx2_ok() && kq && nt >= 2 && (f.d_type == 7 || f.d_type == 8 || f.d_type == 14) &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {   // Q5_1 / Q8_0 / Q6_K down: bit-exact, any group size
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    // 0.2.12: Q5_0 down rows (ggml-cpu's dot, once a token) in 512-bit lanes, the same bits (q50_512_ok checks that on first use): the weights
    // of a block pair are decoded once for all the tokens.  STRATA_NO_Q50_512=1 keeps ggml's dot; STRATA_Q50_512_MIN=N: from N tokens on (default 2).
    static const bool q50_512 = cpu_vnni_ok() && std::getenv("STRATA_NO_Q50_512") == nullptr;
    static const int q50_min = [] { const char* e = std::getenv("STRATA_Q50_512_MIN"); return e ? std::atoi(e) : 2; }();
    if (q50_512 && f.d_type == 6 && nt >= q50_min && f.tail_off == 0 && q50_512_ok()) {
        q50_512_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cpu_avx2_ok() && nt >= mt_min && f.d_type == 20 && iq4nl_mt) {   // #152: the same rule as the gate/up rows
        if (Arithmetic == NativeArithmetic::Default || mt_min <= 1) {
            iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (flavour_avx2() && iq4nl_reference_ok()) {
            iq4nl_reference_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#endif
    }
#if defined(__x86_64__) || defined(_M_X64)
    // R18: AVX-512 VNNI multi-token IQ down rows (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S).
    // STRATA_IQ512_DOWN=1: iq512x_rows (bit-exact with ggml-cpu dot at any nt >= STRATA_IQ512_DOWN_MIN, default 2).
    // STRATA_IQ512_DOWN=2: iq512_rows (16-lane AVX-512, nt >= STRATA_IQ512_DOWN_MIN, default 2).
    static const int iq512_down_mode = [] {
        if (!cpu_avx512_ok()) return 0;
        const char* v = std::getenv("STRATA_IQ512_DOWN");
        return v ? std::atoi(v) : 0;
    }();
    static const int iq512_down_min = [] {
        const char* v = std::getenv("STRATA_IQ512_DOWN_MIN");
        return v ? std::atoi(v) : 2;
    }();
    if (iq512_down_mode > 0 && f.tail_off == 0 && nt >= iq512_down_min && f.d_type > 0 && f.d_type < 32 &&
        (f.d_type == 16 || f.d_type == 17 || f.d_type == 18 || f.d_type == 21 || f.d_type == 22)) {
        if (iq512_down_mode == 2 && Arithmetic == NativeArithmetic::Default && iq512_supported(f.d_type)) {
            iq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (iq512_down_mode == 1 && iq512x_supported(f.d_type)) {
            static std::atomic<int> x512_down_cache[32] = {
                -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
            };
            int ok = x512_down_cache[f.d_type].load(std::memory_order_acquire);
            if (ok < 0) {
                ok = x512_one_ok(f.d_type) ? 1 : 0;
                x512_down_cache[f.d_type].store(ok, std::memory_order_release);
            }
            if (ok == 1) {
                iq512x_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
                return;
            }
        }
    }
#endif
    // the older-CPU tier: IQ4_NL and Q2_0 down rows in 128-bit (ggml-cpu's dots for both are scalar here)
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_IQ128") == nullptr;
    if (avx1 && iq128_down_supported(f.d_type)) {
        iq128_down_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    float sd = 1.f;                                   // NVFP4: the expert's s_down (see native_gu_rows)
    if (f.tail_off) std::memcpy(&sd, blob + f.tail_off + 2 * sizeof(float), sizeof sd);
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("STRATA_NO_NVFP4_512") == nullptr;
    if (f.d_type == kNvfp4Type && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("STRATA_NO_NVFP4_256") == nullptr;   // see above
    if (f.d_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    if (f.d_type == kBf16Type) {
        if (cpu_avx2_ok() && bf16_256_fits(n)) {
            bf16_256_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
            return;
        }
        auto bf16_f32 = [](uint16_t h) -> float {
            uint32_t u = (uint32_t) h << 16;
            float fv;
            std::memcpy(&fv, &u, sizeof fv);
            return fv;
        };
        for (int r = r0; r < r1; ++r) {
            const uint16_t* dr = (const uint16_t*) (blob + f.down_off + (size_t) r * f.d_row);
            for (int t = 0; t < nt; ++t) {
                const float* h = (const float*) hq[t];
                float s = 0.f;
                for (int k = 0; k < n; ++k) s += bf16_f32(dr[k]) * h[k];
                out[t][r] = s;
            }
        }
        return;
    }
    const Tr dot = traits(f.d_type);
#if defined(STRATA_OWN_CPU_QUANT)
    // Bit-exact multi-token down rows (e.g., IQ3_S): decodes each weight block once per 4-token tile (1.5x-2.0x over 1-token opt, 2.8x-3.8x over baseline).
    if (nt >= 2 && (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        if (const strata::quant::DotMtKernel* mt =
                strata::quant::dot_mt_kernel((strata::quant::Type) f.d_type, strata::quant::Arith::Avx2)) {
            mt->fn(n, blob + f.down_off, f.d_row, hq, nt, out, r0, r1, sd);
            return;
        }
    }
    static const bool avx2_iq_down = cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr;
    if (avx2_iq_down && nt >= 2 && f.tail_off == 0 &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2() && !flavour_avx512())) &&
        iq256x_supported(f.d_type)) {
        iq256x_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    static const int x4_mode = strata::quant::dot_x4_mode(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"));   // see native_gu_rows_impl
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || flavour_avx2()))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.d_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    const int pf_rows = row_pf_bytes() > 0 ? (int) ((size_t) (row_pf_bytes() + (int) f.d_row - 1) / f.d_row) : 0;
    const int pf_hint = row_pf_hint();
    if (pf_rows > 0 && row_pf_prologue() != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k)
            row_prefetch_range(blob + f.down_off + (size_t) (r0 + k) * f.d_row, f.d_row, pf_hint);
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
            if (pf_rows > 0 && r + pf_rows < r1) {
                const int pf_n = std::min(4, r1 - (r + pf_rows));
                row_prefetch_range(dr + (size_t) pf_rows * f.d_row, (size_t) pf_n * f.d_row, pf_hint);
            }
            for (int t = 0; t < nt; ++t) {
                float s4[4];
                x4->fn(n, s4, dr, f.d_row, hq[t]);
                for (int k = 0; k < 4; ++k) out[t][r + k] = s4[k] * sd;
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        if (pf_rows > 0 && r + pf_rows < r1) row_prefetch_range(dr + (size_t) pf_rows * f.d_row, f.d_row, pf_hint);
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot.dot(n, &s, dr, hq[t]);
            out[t][r] = s * sd;
        }
    }
}

// Keep one dispatch implementation: only width-sensitive IQ kernels need a different arithmetic path.
// Already invariant kernels (including NVFP4) retain their shared decoding and scale handling.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                    float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::Default>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                      float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::Default>(f, blob, hq, nt, out, r0, r1);
}

void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, hq, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
